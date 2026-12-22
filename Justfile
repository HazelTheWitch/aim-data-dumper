run *ARGUMENTS:
    cargo run --release --features bevy/dynamic_linking,bevy/dev -- {{ARGUMENTS}}

build: validate
    cargo build --release

build-web: validate
    cargo build --profile wasm-release

validate: check clippy test

check:
    cargo check --all-targets --workspace

clippy:
    cargo clippy --all-targets --workspace

test:
    cargo test --all-targets --workspace

fix:
    cargo fix --all-targets --workspace --allow-staged
    cargo clippy --all-targets --workspace --allow-dirty --fix
