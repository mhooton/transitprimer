"""Machinery shared by the interactive graphics.

Every widget takes ``interactive=None``: inside a notebook it is shown with its
controls, and anywhere else (a script, the test suite, the documentation build)
it is drawn as a still. ``interactive=False`` always draws the still.

When drawing a still, the widget code runs unchanged against stand-in controls
(:class:`_Control`) that hold a value and, like the real ones, redraw the
figure when it changes. So the still is exactly the figure the widget would
show for those settings, and :func:`sweep_html` can replay a widget's Play
sweep as an animation for pages that cannot run Python.
"""

import contextlib
import functools
import importlib.util
import inspect
import math
import numbers
import sys

import numpy as np
import matplotlib.pyplot as plt


def _check_scale(scale):
    """``scale`` as a float, or a ValueError if it is not a positive number."""
    if (isinstance(scale, bool) or not isinstance(scale, numbers.Real)
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError(
            f"scale must be a positive number, such as 0.7 or 1.5; got {scale!r}")
    return float(scale)


def notebook_style(font_size=None):
    """Draw with the base font size the graphic was designed at (if given),
    at the size its ``scale`` argument asks for, without changing the user's
    own matplotlib settings.

    ``scale`` multiplies the figure's dots per inch, relative to the user's
    own setting. The figure keeps its size in inches, so text, lines and
    markers all grow or shrink together and the layout is unchanged; only
    the number of pixels it takes on screen changes. Every graphic takes
    its resolution from the settings, so this one place sizes all of them.
    """
    def decorate(func):
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            scale = _check_scale(bound.arguments.get("scale", 1.0))
            rc = {"figure.dpi": plt.rcParams["figure.dpi"] * scale}
            if font_size is not None:
                rc["font.size"] = font_size
            with plt.rc_context(rc):
                return func(*args, **kwargs)
        wrapper.font_size = font_size
        return wrapper
    return decorate


def restyled(callback):
    """Let a callback that draws later keep the graphic's style.

    ipywidgets' ``interactive`` and button handlers call back after the
    graphic has returned, outside :func:`notebook_style`, so a figure drawn
    then would take the user's own font size and resolution. Wrapped while
    the graphic is running, the callback draws with the same settings."""
    rc = {key: plt.rcParams[key] for key in ("font.size", "figure.dpi")}

    @functools.wraps(callback)
    def wrapper(*args, **kwargs):
        with plt.rc_context(rc):
            return callback(*args, **kwargs)
    return wrapper


def px(width, scale):
    """A control's width in CSS pixels, scaled with its figure."""
    return f"{round(width * scale)}px"


def use_widgets(interactive):
    """Decide whether to show live controls (True) or draw a still (False)."""
    if interactive is False:
        return False
    try:
        if importlib.util.find_spec("ipywidgets") is None:
            raise ImportError
        from IPython import get_ipython
        if get_ipython() is None:
            raise ImportError
    except ImportError:
        if interactive:
            print("Interactive controls are not available here; "
                  "drawing a still instead.")
        return False
    return True


_made = None     # while recording, the stand-in controls made so far


@contextlib.contextmanager
def _recording():
    """Collect the stand-in controls a still creates, so they can be moved."""
    global _made
    _made = []
    try:
        yield _made
    finally:
        _made = None


class _Control:
    """Stands in for an ipywidgets control when a graphic is drawn as a
    still. It holds a value and, like the real thing, calls its observers
    when the value changes; everything else is ignored."""

    def __init__(self, children=(), value=None, **kwargs):
        self.children = children
        self._value = value
        self._observers = []
        self.disabled = False
        self.description = kwargs.get("description")
        self.min = kwargs.get("min")
        self.max = kwargs.get("max")
        if _made is not None:
            _made.append(self)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, new):
        old, self._value = self._value, new
        if new != old:
            for handler in list(self._observers):
                handler({"name": "value", "old": old, "new": new,
                         "owner": self, "type": "change"})

    def observe(self, handler, names=None, **kwargs):
        self._observers.append(handler)

    def close(self):
        pass


class _StillControls:
    """The parts of ipywidgets the graphics use, as stand-ins."""
    FloatSlider = Checkbox = Play = ToggleButtons = HBox = VBox = _Control

    @staticmethod
    def Layout(**kwargs):
        return None


def controls(live):
    """ipywidgets itself when live, otherwise the stand-ins."""
    if live:
        import ipywidgets
        return ipywidgets
    return _StillControls


def sweep_html(graphic, slider, frames=60, interval=100, dpi=60, **kwargs):
    """A widget's sweep as a self-contained HTML/JavaScript animation.

    The widget ``graphic`` is drawn once as a still (with ``kwargs``), and the
    slider whose description is ``slider`` is then moved evenly from its
    minimum to its maximum, one frame at a time, exactly as Play moves it.
    ``interval`` is the time between frames in milliseconds. Frames are
    JPEG, to keep pages light.
    """
    from matplotlib.animation import FuncAnimation

    rc = {"font.size": getattr(graphic, "font_size", None) or plt.rcParams["font.size"],
          "savefig.dpi": dpi,
          "animation.frame_format": "jpeg"}   # about half the size of PNG
    with plt.rc_context(rc):
        with _recording() as made:
            fig = graphic(interactive=False, **kwargs)
        moving = next(c for c in made if c.description == slider)
        values = np.linspace(moving.min, moving.max, frames)

        def step(i):
            moving.value = float(values[i])

        anim = FuncAnimation(fig, step, frames=frames, interval=interval)
        html = anim.to_jshtml(default_mode="loop")
    plt.close(fig)
    return html


def enable_colab_widgets():
    """Colab shows third-party widgets only once its custom widget manager is
    switched on. Elsewhere there is nothing to do."""
    if "google.colab" in sys.modules:
        from google.colab import output
        output.enable_custom_widget_manager()


def ensure_widget_backend(retry_call="the widget function"):
    """Switch matplotlib to the interactive ipympl ('widget') backend, so the
    widgets display on the first call with no runtime restart.

    Colab quirk: a same-session ``pip install`` can leave two
    'matplotlib-inline' metadata copies on the import path, after which
    matplotlib's backend registry aborts with "Entry point name 'inline'
    duplicated" the first time ``%matplotlib widget`` scans backend entry
    points. We patch entry-point discovery to keep one entry per name and
    retry. ``retry_call`` names the call to re-run if a restart is still
    needed."""
    from IPython import get_ipython
    ip = get_ipython()

    def _dedupe_backend_entry_points():
        # Colab can expose two 'matplotlib.backend' entry points named 'inline'
        # with DIFFERENT modules (its own inline backend vs matplotlib-inline),
        # so matplotlib's registry aborts with "Entry point name 'inline'
        # duplicated". Wrap the registry validator to keep one entry point per
        # name, drop the partial state left by the failed scan, and force a
        # clean reload. (Patching importlib.metadata does not work: registry.py
        # binds its own reference and the clash is name-vs-module, not value.)
        try:
            import matplotlib.backends
            reg = matplotlib.backends.backend_registry
        except Exception:
            return
        if not getattr(reg, '_mpl_dedupe_patched', False):
            _orig = reg._validate_and_store_entry_points

            def _validate_unique(entries):
                seen, uniq = set(), []
                for name, module in entries:
                    key = str(name).lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    uniq.append((name, module))
                return _orig(uniq)

            reg._validate_and_store_entry_points = _validate_unique
            reg._mpl_dedupe_patched = True
        try:
            reg._backend_to_gui_framework.clear()
            reg._name_to_module.clear()
            reg._name_to_module['notebook'] = 'nbagg'
            reg._loaded_entry_points = False
        except Exception:
            pass

    def _activate():
        ip.run_line_magic('matplotlib', 'widget')

    try:                                   # 1) clean environment: just works
        _activate()
        return
    except Exception:
        pass
    _dedupe_backend_entry_points()         # 2) fix duplicate 'inline', retry
    try:
        _activate()
    except Exception as e:
        raise RuntimeError(
            "Could not switch on the interactive 'widget' (ipympl) backend. "
            'Install it with  pip install "transitprimer[notebook]" , restart '
            "the runtime, and call " + retry_call + " again."
        ) from e


# --- bounded-memory widget management ----------------------------------------
# Calling the widgets many times would otherwise pile up Figures (kept alive by
# pyplot) and ipywidgets (kept alive by the widget registry). Each call first
# closes whichever widget is currently shown, so at most ONE live widget exists
# at a time. (Scrolling back to an earlier one therefore shows a closed, frozen
# widget: the intended trade-off for bounded memory.)
LIVE_WIDGETS = []


def _close_widget_tree(w):
    # recursively close a widget and all its children (sliders, canvas, ...)
    for child in getattr(w, 'children', ()) or ():
        _close_widget_tree(child)
    try:
        w.close()
    except Exception:
        pass


def close_live_widgets():
    """Close the figure and controls of any widget currently shown."""
    while LIVE_WIDGETS:
        fig, box = LIVE_WIDGETS.pop()
        try:
            plt.close(fig)
        except Exception:
            pass
        _close_widget_tree(box)
