# Contributing tutorials

The tutorials are notebooks in MyST Markdown, in the manner of `numpy-tutorials`.
The docs environment in `pixi.toml` installs what they import, and the build of the manual runs them:

```bash
pixi run -e docs docbld
```

To edit one in the browser:

```bash
uv run --all-extras --with jupyterlab --with jupytext --with pandas --with plotnine jupyter lab
```
