# API reference

The graphics are documented beside their pictures, under {doc}`graphics/index`.

## Fitting

```{eval-rst}
.. autoclass:: transitprimer.TransitFit
   :members:

.. autofunction:: transitprimer.simulated_transit

.. py:data:: transitprimer.SIMULATED_TRUTH

   The true values behind :func:`~transitprimer.simulated_transit`, as
   ``{name: value}``, with times in days and durations in hours.
```

## Transit model

```{eval-rst}
.. autofunction:: transitprimer.transit_flux

.. autofunction:: transitprimer.quadratic_ld_flux

.. autofunction:: transitprimer.orbit_separation
```

## Light curve to orbit, and back

```{eval-rst}
.. autofunction:: transitprimer.observables_to_physical

.. autofunction:: transitprimer.physical_to_observables

.. autofunction:: transitprimer.max_flat_duration

.. autofunction:: transitprimer.b_from_t23

.. autofunction:: transitprimer.t23_from_b

.. autofunction:: transitprimer.orbit_from_b
```
