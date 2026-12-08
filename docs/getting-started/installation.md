# Installation

## Science users

- Create and activate a virtual/conda environment with Python 3.11 to 3.13, e.g:

    ```bash
    conda create -n scope-env python=3.11
    conda activate scope-env
    ```

- Install the latest release of `scope-ml` from PyPI:

    ```bash
    pip install scope-ml
    ```

    With [uv](https://docs.astral.sh/uv/), `uv venv && uv pip install scope-ml` does both steps.

- In the directory of your choice, run the initialization script. This will create the required directories and copy the necessary files to run the code:

    ```bash
    scope-initialize
    ```

- For accelerated period finding, install [periodfind](https://github.com/ZwickyTransientFacility/periodfind). The GPU (CUDA) backend requires `nvcc`; the CPU (Rust) backend requires `maturin`:

    ```bash
    # GPU backend
    pip install cython numpy && pip install -e .
    # CPU backend
    cd rust && maturin develop --release
    ```

- Change directories to `scope` and modify `config.yaml` to finish the initialization process. This config file is used by default when running all scripts. You can also specify another config file using the `--config-path` argument.

## Developers/contributors

- Create your own fork of the [scope repository](https://github.com/ZwickyTransientFacility/scope) by clicking the "fork" button. Then, decide whether you would like to use HTTPS (easier for beginners) or SSH.
- Following one set of instructions below, clone (download) your copy of the repository, and set up a remote called `upstream` that points to the main `scope` repository.

### HTTPS

```bash
git clone https://github.com/<yourname>/scope.git && cd scope
git remote add upstream https://github.com/ZwickyTransientFacility/scope.git
```

### SSH

- [Set up SSH authentication with GitHub](https://help.github.com/en/github/authenticating-to-github/connecting-to-github-with-ssh).

```bash
git clone git@github.com:<yourname>/scope.git && cd scope
git remote add upstream git@github.com:ZwickyTransientFacility/scope.git
```

### Setting up your environment (Windows/Linux/macOS)

We use [uv](https://docs.astral.sh/uv/) to manage the development environment. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), then, from the `scope` directory that contains `pyproject.toml`, run:

```bash
uv sync
```

This creates `.venv` with the exact versions pinned in `uv.lock`, installs `scope` in editable mode, and adds the dev tools (`pytest`, `pre-commit`, `mkdocs-material`). Python 3.11 to 3.13 are supported; uv downloads one if needed, and `uv sync --python 3.11` picks a specific version.

Run commands inside the environment with `uv run`, e.g. `uv run scope-test-limited`, or activate it with `source .venv/bin/activate`.

When you change dependencies in `pyproject.toml`, run `uv lock` and commit the updated `uv.lock`. CI installs with `uv sync --locked`, which fails if the lock file is out of date.

#### Install the pre-commit hook

We use `black` to format the code and `flake8` to verify that code complies with [PEP8](https://www.python.org/dev/peps/pep-0008/). Install the pre-commit hook as follows:

```bash
uv run scope-develop
```

This will check your changes before each commit to ensure that they conform with our code style standards. We use black to reformat Python code.

The pre-commit hook will lint *changes* made to the source. `uv run scope-lint` lints every file.

#### Create and modify config.yaml

From the included `config.defaults.yaml`, make a copy called `config.yaml`:

```bash
cp config.defaults.yaml config.yaml
```

Edit `config.yaml` to include Kowalski instance and Fritz tokens in the associated empty `token:` fields.

#### (Optional) Install `periodfind`

For accelerated period finding, install [periodfind](https://github.com/ZwickyTransientFacility/periodfind). The CPU (Rust) backend requires `maturin` and a Rust toolchain. To build it into the `scope` environment, from your `periodfind` checkout:

```bash
uv pip install --python /path/to/scope/.venv/bin/python maturin
cd rust
source /path/to/scope/.venv/bin/activate
maturin develop --release --uv
```

Run `conda deactivate` first if a conda environment is active: `maturin` refuses to run with both a conda environment and a virtualenv active.

Then put the `periodfind` checkout on your `PYTHONPATH`. `uv run` keeps the backend installed, since it only adds missing packages; `uv sync` removes it, so rebuild it after a sync.

The GPU (CUDA) backend requires `nvcc`; see the `periodfind` README.

#### Testing

Run `uv run scope-test` to test your installation. Note that for the test to pass, you will need access to the Kowalski database. If you do not have Kowalski access, you can run `uv run scope-test-limited` to run a more limited (but still useful) set of tests. The unit tests run with `uv run pytest tests`.

### Troubleshooting

If a package fails to install, check that it publishes a wheel for your platform and Python version, and try another supported Python with `uv sync --python 3.11`. On macOS, use an arm64 Python on Apple silicon: some dependencies (e.g. `llvmlite`) have no x86_64 macOS wheels.

#### Known issues

- Using `pip` to install `healpy` on an arm64 Mac can raise an error upon import. We recommend including `h5py` as a requirement during the creation of your `conda` environment.
- On Windows machines, `healpy` and `cesium` raise errors upon installation.
    - For `healpy`, see [this guide](https://healpy.readthedocs.io/en/latest/install.html#installation-on-windows-through-the-windows-subsystem-for-linux) for a potential workaround.
    - For `cesium`, try to install from the [source](https://cesium-ml.org/docs/install.html#from-source) within `scope`. If you will not be running feature generation, this is not a critical error, but there will be points in the code that fail (e.g. `scope.py test`, `tools/generate_features.py`).
