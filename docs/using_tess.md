# Using TESS

TESS watches one strip of sky for a sector of about four weeks through a red
bandpass, recording the brightness of selected stars every two minutes. Its
pixels are large, 21 arcseconds across, so the light of several stars often
falls in the same pixel.

The graphics take these numbers from one module, {mod}`transitprimer.tess`:

```{include} _generated/tess_table.md
```

The TESS-related graphics, wherever they live:

- {func}`~transitprimer.graphics.interactive_injection` ({doc}`graphics/detection`):
  could TESS see this planet around this star?
- {func}`~transitprimer.graphics.angular_ladder_figure` ({doc}`graphics/observing`):
  how big a TESS pixel is.
- {func}`~transitprimer.graphics.planck_figure`,
  {func}`~transitprimer.graphics.depth_vs_wavelength_figure` and
  {func}`~transitprimer.graphics.beb_explorer` ({doc}`graphics/false_positives`):
  what the TESS band does to a blend.
- {func}`~transitprimer.graphics.ephemeris_forecast_figure` ({doc}`graphics/fitting`):
  why the gaps between TESS sectors matter.

```{eval-rst}
.. automodule:: transitprimer.tess
```
