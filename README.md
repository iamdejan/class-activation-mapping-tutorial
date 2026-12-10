# Class Activation Mapping (CAM) Tutorial

This is a repository for me to learn CAM and Grad-CAM. 

## Prerequisites

Before running this program, ensure you have the following installed:

1. **Pixi** - A package manager for Rust and other languages. Install it by following the official guide at [https://pixi.prefix.dev/latest/](https://pixi.prefix.dev/latest/).

2. **Download Dependencies** - Once Pixi is installed, run the following command to download all project dependencies:
   ```bash
   pixi install
   ```

3. **Pre-commit Hooks** - Install the pre-commit hooks to ensure code quality:
   ```bash
   pixi run pre-commit install --hook-type pre-push
   ```

## Run the Program

Use Pixi to run it:
   ```bash
   pixi run xai {{ dataset }}
   ```
where valid values for `{{ dataset }}` are:
- `simple`: A simple dataset containing 16x16 horizontal or vertical white bar images.
- `mnist`: The famous handwritten digit dataset.
- `cifar10`: A dataset containing colored images.

### Available Commands

| Command | Description |
|---------|-------------|
| `pixi run lint-ci` | Run lint check using ruff |
| `pixi run lint-fix` | Auto-fix linting issues using ruff |
