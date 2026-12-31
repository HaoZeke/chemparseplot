`chemparseplot.api.suite_pins` calls `rgpycrumbs.api.suite_pins`.
A missing rgpycrumbs install returns an empty dict and stays silent.
No `rgpycrumbs.api` module warns that release 1.11.0 is required.
No callable `suite_pins` warns the same way.
Both of those warnings return an empty dict.
An import error while loading `rgpycrumbs.api` warns with that error.
That warning also returns an empty dict.
On rgpycrumbs 1.10.10 a project file pinned numpy to 1.26.4.
That file also pinned scipy to 1.11.4.
`RGPKGS_LOCK_PINS` was `{"numpy": "2.0.0"}`.
The old call returned `{"numpy": "1.26.4", "scipy": "1.11.4"}`.
The same inputs now return `{}`.
On 1.10.10 the environment pin alone returned `{"numpy": "2.0.0"}`.
That call now returns `{}`.
