use std::{
    collections::VecDeque,
    f32::consts::{self, TAU},
    fs::{self, File},
    iter::zip,
    ops::RangeInclusive,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use arrow::{
    array::{BooleanBuilder, Float32Builder, StructArray, UInt32Builder},
    datatypes::{DataType, Field, Schema},
};
use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    input::{
        common_conditions::input_just_pressed,
        mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine},
    },
    mesh::{CylinderMeshBuilder, RectangleMeshBuilder},
    prelude::*,
    time::Stopwatch,
    window::{CursorGrabMode, CursorOptions, PresentMode, PrimaryWindow},
};
use bevy_rand::{global::GlobalRng, plugin::EntropyPlugin, prelude::WyRand};
use chrono::Utc;
use clap::Parser;
use parquet::{arrow::ArrowWriter, basic::Encoding, file::properties::WriterProperties};
use rand::{Rng, RngExt};
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

pub const DEFAULT_CONFIG: &str = include_str!("../default_config.toml");

#[derive(Debug, Resource, Parser)]
pub struct Arguments {
    #[clap(short, long, env = "AIM_TRACKER_FIELD_OF_VIEW", default_value = "105")]
    pub field_of_view: f32,
    #[clap(short, long, env = "AIM_TRACKER_SENSITIVITY", default_value = "3")]
    pub sensitivity: f32,
    #[clap(short, long, env = "AIM_TRACKER_CONFIG", default_value = "config.toml")]
    pub config: PathBuf,
}

impl Arguments {
    pub fn output_path(&self) -> PathBuf {
        let now = Utc::now();

        now.format("./aim-data-%Y-%m-%d-%H-%M-%S.pq")
            .to_string()
            .into()
    }

    pub fn sensitivity_scale_factor(&self) -> f32 {
        self.sensitivity / 1000.0
    }

    pub fn config(&self) -> Config {
        if !self.config.exists() {
            if let Err(err) = fs::write(&self.config, DEFAULT_CONFIG) {
                panic!(
                    "Error while attempting to write default config at {:?}: {err:#?}",
                    self.config
                );
            }
        }

        let text = fs::read_to_string(&self.config)
            .unwrap_or_else(|err| panic!("Could not read config at {:?}: {err:#?}", self.config));

        toml::from_str(&text).unwrap_or_else(|mut err| {
            err.set_input(Some(&text));

            panic!("Could not parse config at {:?}: {err}", self.config)
        })
    }
}

mod color {
    use bevy::color::{Color, ColorToPacked};
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S>(color: &Color, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let [r, g, b] = color.to_srgba().to_u8_array_no_alpha();
        let hex = format!("#{r:02X}{g:02X}{b:02X}");

        serializer.serialize_str(&hex)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Color, D::Error>
    where
        D: Deserializer<'de>,
    {
        let hex = String::deserialize(deserializer)?;

        let Some(digits) = hex.strip_prefix('#') else {
            return Err(D::Error::custom("color must start with '#'"));
        };

        if let Ok(color) = u32::from_str_radix(&digits, 16)
            && digits.len() == 6
        {
            return Ok(Color::srgb_u32(color));
        }

        Err(D::Error::custom("colors must be 6 hexadeciaml digits"))
    }
}

#[derive(Debug, Resource, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Config {
    pub behavior: Behavior,
    #[serde(default)]
    pub appearance: Appearance,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Behavior {
    pub respawn_delay: RespawnDelay,
    pub ghost_count: u32,
    pub play_area: PlayArea,
    pub target_size: f32,
    pub placement: Placement,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct Placement {
    #[serde(flatten)]
    pub distribution: Distribution2d,
    pub relative: bool,
    pub wrapping: bool,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            distribution: Distribution2d::Cartesian {
                x: Distribution1d::Uniform {
                    minimum: None,
                    maximum: None,
                },
                y: Distribution1d::Uniform {
                    minimum: None,
                    maximum: None,
                },
            },
            relative: false,
            wrapping: false,
        }
    }
}

impl Behavior {
    pub fn sample_next_target(&self, last: Vec2, rng: &mut impl Rng) -> Vec2 {
        let value = match &self.placement.distribution {
            Distribution2d::Cartesian { x, y } => {
                let mut maximum = Vec2::new(self.play_area.width, self.play_area.height);
                let mut minimum = -maximum;

                if self.placement.relative && !self.placement.wrapping {
                    maximum -= last;
                    minimum -= last;
                }

                let x = x.sample(minimum.x, maximum.x, rng);
                let y = y.sample(minimum.y, maximum.y, rng);

                Vec2::new(x, y)
            }
            Distribution2d::Polar { radius, angle } => {
                let radius = radius.sample(
                    0.0,
                    Vec2::new(self.play_area.width, self.play_area.height).length(),
                    rng,
                );
                let angle = angle.sample(0.0, TAU, rng);

                Vec2::from_angle(angle) * radius
            }
        };

        let maximum = Vec2::new(self.play_area.width, self.play_area.height);
        let minimum = -maximum;

        let next = if self.placement.relative {
            value + last
        } else {
            value
        };

        if self.placement.wrapping {
            (next - minimum).rem_euclid(maximum - minimum) + minimum
        } else {
            next.clamp(minimum, maximum)
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", untagged)]
pub enum Distribution2d {
    Cartesian {
        x: Distribution1d,
        y: Distribution1d,
    },
    Polar {
        #[serde(alias = "r")]
        radius: Distribution1d,
        #[serde(alias = "theta")]
        angle: Distribution1d,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "distribution")]
pub enum Distribution1d {
    Full,
    Constant {
        value: f32,
    },
    Uniform {
        #[serde(alias = "min", default)]
        minimum: Option<f32>,
        #[serde(alias = "max", default)]
        maximum: Option<f32>,
    },
    Gaussian {
        #[serde(alias = "mu")]
        mean: f32,
        #[serde(alias = "sigma")]
        standard_deviation: f32,
    },
}

impl Distribution1d {
    pub fn sample(&self, min: f32, max: f32, rng: &mut impl Rng) -> f32 {
        match self {
            Distribution1d::Full => rng.random_range(min..=max),
            Distribution1d::Constant { value } => value.clamp(min, max),
            Distribution1d::Uniform { minimum, maximum } => rng
                .random_range(minimum.unwrap_or(min)..=maximum.unwrap_or(max))
                .clamp(min, max),
            Distribution1d::Gaussian {
                mean,
                standard_deviation,
            } => {
                let normal = Normal::new(*mean, *standard_deviation).unwrap();

                normal.sample(rng).clamp(min, max)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct PlayArea {
    pub width: f32,
    pub height: f32,
    pub distance: f32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RespawnDelay {
    Constant(u64),
    Range(u64, u64),
}

impl RespawnDelay {
    pub fn range(&self) -> RangeInclusive<u64> {
        match self {
            RespawnDelay::Constant(delay) => *delay..=*delay,
            RespawnDelay::Range(minimum, maximum) => *minimum..=*maximum,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Appearance {
    pub crosshair_size: f32,
    #[serde(with = "color")]
    pub crosshair_color: Color,
    #[serde(with = "color")]
    pub target_color: Color,
    #[serde(with = "color")]
    pub play_area_color: Color,
    #[serde(with = "color")]
    pub inactive_area_color: Color,
}

impl Appearance {
    pub fn crosshair(&self) -> Crosshair {
        Crosshair {
            color: self.crosshair_color,
            size: self.crosshair_size,
        }
    }
}

impl Default for Appearance {
    fn default() -> Self {
        Self {
            crosshair_size: 4.0,
            crosshair_color: Color::WHITE,
            target_color: Color::BLACK,
            play_area_color: Color::srgb_u32(0xaaaaaa),
            inactive_area_color: Color::srgb_u32(0x333333),
        }
    }
}

#[derive(Component)]
pub struct Player;

#[derive(Resource)]
pub struct Calibration {
    pub moved: f32,
}

impl Calibration {
    pub fn sensitivity(&self) -> Option<f32> {
        if self.moved.abs() < 1.0 {
            return None;
        }

        Some(consts::PI * 1000.0 / self.moved.abs())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, States)]
pub enum GameState {
    #[default]
    Idle,
    Calibration,
    Recording,
}

#[derive(Component)]
pub struct StateText;

#[derive(Resource)]
pub struct TargetAssets {
    pub material: Handle<StandardMaterial>,
    pub mesh: Handle<Mesh>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Crosshair {
    pub color: Color,
    pub size: f32,
}

impl Crosshair {
    pub fn scene(&self) -> impl Scene {
        bsn! {
            Node {
                margin: UiRect::all(Val::Auto),
                width: Val::Px({self.size}),
                height: Val::Px({self.size}),
            }
            BackgroundColor({self.color})
        }
    }
}

#[derive(Resource)]
pub struct TargetQueue {
    locations: VecDeque<Vec3>,
    ghosts: Vec<Entity>,
}

impl FromWorld for TargetQueue {
    fn from_world(world: &mut World) -> Self {
        let ghost_count = world.resource::<Config>().behavior.ghost_count;

        let mut ghosts = Vec::with_capacity(ghost_count as usize);

        for _ in 0..ghost_count {
            ghosts.push(world.spawn(GhostTarget).id());
        }

        Self {
            locations: VecDeque::with_capacity(ghost_count as usize + 1),
            ghosts,
        }
    }
}

fn refill_target_queue(
    mut queue: ResMut<TargetQueue>,
    config: Res<Config>,
    mut rng: Single<&mut WyRand, With<GlobalRng>>,
    mut ghosts: Query<&mut Transform, With<GhostTarget>>,
) {
    let PlayArea { distance, .. } = config.behavior.play_area;

    let count = config.behavior.ghost_count as usize + 1;

    let mut last = queue
        .locations
        .back()
        .map(|location| location.truncate())
        .unwrap_or_default();

    for _ in 0..(count - queue.locations.len()) {
        let next = config.behavior.sample_next_target(last, &mut rng);
        last = next;

        queue.locations.push_back(next.extend(-distance));
    }

    for (location, ghost) in zip(queue.locations.iter(), queue.ghosts.iter()) {
        let mut transform = ghosts.get_mut(*ghost).expect("could not get ghost");

        transform.translation = *location;
    }
}

fn calibrate_sensitivity(
    mut commands: Commands,
    calibration: Option<Res<Calibration>>,
    mut arguments: ResMut<Arguments>,
    mut next_state: ResMut<NextState<GameState>>,
) {
    match calibration {
        Some(calibration) => {
            let Some(sensitivity) = calibration.sensitivity() else {
                return;
            };

            info!("Completed calibration: {sensitivity}");

            arguments.sensitivity = sensitivity;
            commands.remove_resource::<Calibration>();
            next_state.set(GameState::Idle);
        }
        None => {
            commands.insert_resource(Calibration { moved: 0.0 });
            next_state.set(GameState::Calibration);
        }
    }
}

fn update_calibration(mut calibration: ResMut<Calibration>, motion: Res<AccumulatedMouseMotion>) {
    calibration.moved += motion.delta.x;
}

fn update_state_text(
    mut text: Single<&mut Text, With<StateText>>,
    arguments: Res<Arguments>,
    state: Res<State<GameState>>,
    calibration: Option<Res<Calibration>>,
    recording_state: Option<Res<RecordingState>>,
) {
    text.0 = match state.get() {
        GameState::Idle => format!("Idle: sensitivity {:.9}", arguments.sensitivity),
        GameState::Calibration => {
            format!(
                "Calibration: {}",
                calibration
                    .unwrap()
                    .sensitivity()
                    .map_or(String::new(), |s| format!("{s:.4}"))
            )
        }
        GameState::Recording => {
            format!("Recording: {}", recording_state.unwrap().count)
        }
    };
}

fn handle_look(
    player: Single<(Entity, &ChildOf), With<Player>>,
    mut transforms: Query<&mut Transform>,
    motion: Res<AccumulatedMouseMotion>,
    arguments: Res<Arguments>,
    config: Res<Config>,
) {
    let delta = -motion.delta * arguments.sensitivity_scale_factor();

    let (player, ChildOf(parent)) = player.into_inner();

    let [mut transform, mut parent_transform] = transforms.get_many_mut([player, *parent]).unwrap();

    let pitch = transform.rotation.to_euler(EulerRot::XYZ).0;
    let yaw = parent_transform.rotation.to_euler(EulerRot::XYZ).1;

    let maximum_yaw = f32::atan2(
        config.behavior.play_area.width,
        config.behavior.play_area.distance,
    );
    let maximum_pitch = f32::atan2(
        config.behavior.play_area.height,
        (1.0 + yaw.sin().powi(2)).sqrt() * config.behavior.play_area.distance,
    );

    transform.rotation =
        Quat::from_rotation_x((pitch + delta.y).clamp(-maximum_pitch, maximum_pitch));
    parent_transform.rotation =
        Quat::from_rotation_y((yaw + delta.x).clamp(-maximum_yaw, maximum_yaw));
}

fn adjust_sensitivity(
    mut arguments: ResMut<Arguments>,
    scroll: Res<AccumulatedMouseScroll>,
    conversion: Res<MouseScrollPixelsPerLine>,
    keys: Res<ButtonInput<KeyCode>>,
) {
    let step_size = match (
        keys.pressed(KeyCode::ShiftLeft),
        keys.pressed(KeyCode::ControlLeft),
    ) {
        (false, false) => 0.1,
        (false, true) => 0.01,
        (true, false) => 0.001,
        (true, true) => 0.0001,
    };

    let steps = scroll.to_lines(&conversion).delta.y;

    arguments.sensitivity *= (1.0f32 + step_size).powf(steps);
}

fn handle_window_lock(
    mut locked: Local<bool>,
    window: Single<(&mut CursorOptions, &Window), With<PrimaryWindow>>,
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
) {
    let (mut cursor, window) = window.into_inner();

    if *locked {
        if keys.just_pressed(KeyCode::Escape) || !window.focused {
            cursor.grab_mode = CursorGrabMode::None;
            cursor.visible = true;
            *locked = false;
        }
    } else {
        if mouse.just_pressed(MouseButton::Left) {
            cursor.grab_mode = CursorGrabMode::Confined;
            cursor.visible = false;
            *locked = true;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub time: f32,
    pub look_location: Vec2,
    pub target_location: Vec2,
    pub clicked: bool,
    pub frame_time: f32,
}

#[derive(Default, Clone, Deref, DerefMut, Resource)]
pub struct Recording(pub Vec<Frame>);

#[derive(Resource)]
pub struct RecordingState {
    pub time: Stopwatch,
    pub next_target: Timer,
    pub count: u32,
}

fn begin_recording(
    mut commands: Commands,
    mut next_state: ResMut<NextState<GameState>>,
    mut rng: Single<&mut WyRand, With<GlobalRng>>,
    config: Res<Config>,
    mut ghosts: Query<&mut Visibility, With<GhostTarget>>,
) {
    commands.insert_resource(RecordingState {
        time: Stopwatch::new(),
        next_target: Timer::new(
            Duration::from_millis(rng.random_range(config.behavior.respawn_delay.range())),
            TimerMode::Once,
        ),
        count: 0,
    });

    commands.init_resource::<Recording>();

    next_state.set(GameState::Recording);

    for mut visibility in &mut ghosts {
        *visibility = Visibility::Visible;
    }
}

#[derive(Debug, Clone, Default, Component)]
pub struct Target;

#[derive(Debug, Clone, Default, Component)]
pub struct GhostTarget;

#[derive(Default, Resource)]
pub struct PlayerAim {
    pub look_location: Vec2,
    pub hit: bool,
}

fn update_player_aim(
    player: Single<&GlobalTransform, With<Player>>,
    target: Option<Single<&GlobalTransform, With<Target>>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut player_aim: ResMut<PlayerAim>,
    config: Res<Config>,
) {
    player_aim.look_location = {
        let direction = player.forward();

        direction.truncate() * -config.behavior.play_area.distance / direction.z
    };

    player_aim.hit = target.is_some_and(|target| {
        mouse.just_pressed(MouseButton::Left)
            && player_aim
                .look_location
                .distance_squared(target.translation().truncate())
                < config.behavior.target_size.powi(2)
    });
}

fn hit_targets(
    mut commands: Commands,
    target: Single<Entity, With<Target>>,
    player_aim: Res<PlayerAim>,
    mut recording_state: ResMut<RecordingState>,
) {
    if !player_aim.hit {
        return;
    }

    recording_state.count += 1;
    commands.entity(*target).despawn();
}

fn restart_target_timer(
    mut recording_state: ResMut<RecordingState>,
    player_aim: Res<PlayerAim>,
    mut rng: Single<&mut WyRand, With<GlobalRng>>,
    config: Res<Config>,
) {
    if player_aim.hit {
        recording_state
            .next_target
            .set_duration(Duration::from_millis(
                rng.random_range(config.behavior.respawn_delay.range()),
            ));
        recording_state.next_target.reset();
    }
}

fn update_recording_state(
    mut commands: Commands,
    mut recording_state: ResMut<RecordingState>,
    time: Res<Time>,
    targets: Query<Entity, With<Target>>,
    target_assets: Res<TargetAssets>,
    mut queue: ResMut<TargetQueue>,
) {
    recording_state.time.tick(time.delta());
    recording_state.next_target.tick(time.delta());

    if recording_state.next_target.just_finished() && targets.is_empty() {
        commands.spawn((
            Target,
            Transform::from_translation(
                queue
                    .locations
                    .pop_front()
                    .expect("location queue was empty"),
            )
            .aligned_by(Vec3::Y, Vec3::NEG_Z, Vec3::NEG_Z, Vec3::Y),
            Mesh3d(target_assets.mesh.clone()),
            MeshMaterial3d(target_assets.material.clone()),
        ));
    }
}

fn record_frame(
    mut recording: ResMut<Recording>,
    target: Option<Single<&GlobalTransform, With<Target>>>,
    recording_state: Res<RecordingState>,
    player_aim: Res<PlayerAim>,
    mouse: Res<ButtonInput<MouseButton>>,
    store: Res<DiagnosticsStore>,
) {
    let frame = Frame {
        time: recording_state.time.elapsed_secs(),
        look_location: player_aim.look_location,
        target_location: target.map_or(Vec2::NAN, |target| target.translation().truncate()),
        clicked: mouse.just_pressed(MouseButton::Left),
        frame_time: store
            .get_measurement(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
            .map_or(f32::NAN, |d| d.value as f32 / 1000.0),
    };

    recording.push(frame);
}

fn leave_recording(
    mut commands: Commands,
    window: Single<&Window, With<PrimaryWindow>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut next_state: ResMut<NextState<GameState>>,
    targets: Query<Entity, With<Target>>,
    mut ghosts: Query<&mut Visibility, With<GhostTarget>>,
) {
    if !window.focused || keys.just_pressed(KeyCode::Escape) {
        next_state.set(GameState::Idle);

        for target in &targets {
            commands.entity(target).despawn();
        }

        for mut visibility in &mut ghosts {
            *visibility = Visibility::Hidden;
        }
    }
}

const BATCH_SIZE: usize = 1024;

fn write_recording(
    recording: Res<Recording>,
    arguments: Res<Arguments>,
) -> Result<(), Box<dyn std::error::Error>> {
    let output_path = arguments.output_path();
    let file = File::create(&output_path)?;

    let properties = WriterProperties::builder()
        .set_column_encoding("target".into(), Encoding::DELTA_BINARY_PACKED)
        .build();

    let schema = Arc::new(Schema::new(vec![
        Field::new("time", DataType::Float32, false),
        Field::new("look_location_x", DataType::Float32, false),
        Field::new("look_location_y", DataType::Float32, false),
        Field::new("target_location_x", DataType::Float32, false),
        Field::new("target_location_y", DataType::Float32, false),
        Field::new("clicked", DataType::Boolean, false),
        Field::new("target", DataType::UInt32, false),
        Field::new("frame_time", DataType::Float32, false),
    ]));

    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(properties))?;

    info!(
        "Writing data to: {output_path:?} ({} frames)",
        recording.len()
    );

    let mut time = Float32Builder::new();
    let mut look_location_x = Float32Builder::new();
    let mut look_location_y = Float32Builder::new();
    let mut target_location_x = Float32Builder::new();
    let mut target_location_y = Float32Builder::new();
    let mut clicked = BooleanBuilder::new();
    let mut target = UInt32Builder::new();
    let mut frame_time = Float32Builder::new();

    let mut current_target = 0;
    let mut was_target = false;

    for chunk in recording.chunks(BATCH_SIZE) {
        for frame in chunk {
            let is_target = !frame.target_location.x.is_nan() && !frame.target_location.y.is_nan();

            if was_target && !is_target {
                current_target += 1;
            }

            was_target = is_target;

            time.append_value(frame.time);
            look_location_x.append_value(frame.look_location.x);
            look_location_y.append_value(frame.look_location.y);
            target_location_x.append_value(frame.target_location.x);
            target_location_y.append_value(frame.target_location.y);
            clicked.append_value(frame.clicked);
            target.append_value(current_target);
            frame_time.append_value(frame.frame_time);
        }

        let batch = StructArray::new(
            schema.fields().clone(),
            vec![
                Arc::new(time.finish()),
                Arc::new(look_location_x.finish()),
                Arc::new(look_location_y.finish()),
                Arc::new(target_location_x.finish()),
                Arc::new(target_location_y.finish()),
                Arc::new(clicked.finish()),
                Arc::new(target.finish()),
                Arc::new(frame_time.finish()),
            ],
            None,
        );

        writer.write(&batch.into())?;

        writer.flush()?;
    }

    writer.close()?;

    Ok(())
}

const HELP_ROWS: &[&str] = &[
    "Scroll to adjust sensitivity (ctrl and/or shift adjust adjustment size)",
    "C - Begin/End Calibration",
    "During calibration, move your mouse left or right by your desired travel distance to cross the valid area",
    "Space - Begin aim tracking",
    "Spheres will appear at random intervals, click on them to progress",
];

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    arguments: Res<Arguments>,
    config: Res<Config>,
    mut window: Single<&mut Window, With<PrimaryWindow>>,
    queue: Res<TargetQueue>,
) {
    window.present_mode = PresentMode::AutoNoVsync;

    commands.spawn_scene(config.appearance.crosshair().scene());

    commands.spawn((
        Text::new("Idle"),
        Node {
            position_type: PositionType::Absolute,
            top: px(20),
            left: px(20),
            ..default()
        },
        StateText,
    ));

    commands.spawn((
        Text::new(HELP_ROWS.join("\n")),
        TextLayout::justify(Justify::Right),
        Node {
            position_type: PositionType::Absolute,
            top: px(20),
            right: px(20),
            ..default()
        },
    ));

    let window_size = window.size();
    let vertical_fov = arguments.field_of_view.to_radians() * window_size.y / window_size.x;

    commands.spawn(Transform::default()).with_child((
        Player,
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: vertical_fov,
            ..default()
        }),
    ));

    commands.spawn((
        Mesh3d(meshes.add(RectangleMeshBuilder::new(
            2.0 * config.behavior.play_area.width,
            2.0 * config.behavior.play_area.height,
        ))),
        Transform::from_xyz(0.0, 0.0, -config.behavior.play_area.distance),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: config.appearance.play_area_color,
            unlit: true,
            ..default()
        })),
    ));

    let target_mesh = meshes.add(CylinderMeshBuilder::new(
        config.behavior.target_size,
        0.1,
        24,
    ));

    commands.insert_resource(TargetAssets {
        mesh: target_mesh.clone(),
        material: materials.add(StandardMaterial {
            base_color: config.appearance.target_color,
            unlit: true,
            ..default()
        }),
    });

    for (index, ghost) in queue.ghosts.iter().rev().enumerate() {
        let alpha = (index + 1) as f32 / (config.behavior.ghost_count + 1) as f32;

        let material = materials.add(StandardMaterial {
            base_color: config.appearance.target_color.with_alpha(alpha),
            unlit: true,
            alpha_mode: AlphaMode::Blend,
            ..default()
        });

        commands.entity(*ghost).insert((
            Transform::default().aligned_by(Vec3::Y, Vec3::NEG_Z, Vec3::NEG_Z, Vec3::Y),
            Visibility::Hidden,
            Mesh3d(target_mesh.clone()),
            MeshMaterial3d(material),
        ));
    }
}

fn main() -> AppExit {
    let arguments = Arguments::parse();
    let config = arguments.config();

    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(EntropyPlugin::<WyRand>::default())
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .init_state::<GameState>()
        .init_resource::<PlayerAim>()
        .insert_resource(ClearColor(config.appearance.inactive_area_color))
        .insert_resource(config)
        .insert_resource(arguments)
        .init_resource::<TargetQueue>()
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            calibrate_sensitivity.run_if(input_just_pressed(KeyCode::KeyC).and_eager(
                |state: Res<State<GameState>>| {
                    [GameState::Idle, GameState::Calibration].contains(state.get())
                },
            )),
        )
        .add_systems(
            Update,
            update_calibration.run_if(in_state(GameState::Calibration)),
        )
        .add_systems(
            Update,
            (handle_look.run_if(not(in_state(GameState::Calibration))),),
        )
        .add_systems(Update, (handle_window_lock, update_state_text))
        .add_systems(Update, adjust_sensitivity.run_if(in_state(GameState::Idle)))
        .add_systems(
            Update,
            begin_recording
                .run_if(in_state(GameState::Idle).and_then(input_just_pressed(KeyCode::Space))),
        )
        .add_systems(Update, record_frame.run_if(in_state(GameState::Recording)))
        .add_systems(
            OnExit(GameState::Recording),
            write_recording.pipe(|result: In<Result<(), Box<dyn std::error::Error>>>| {
                let _ = result
                    .0
                    .inspect_err(|err| error!("Error while writing data: {err}"));
            }),
        )
        .add_systems(
            Update,
            (
                update_recording_state,
                update_player_aim,
                hit_targets,
                restart_target_timer,
                leave_recording,
            )
                .chain()
                .run_if(in_state(GameState::Recording)),
        )
        .add_systems(PreUpdate, refill_target_queue)
        .run()
}
