"""The TESS numbers used by the graphics, kept in one place.

These are plain numbers, with the unit in each name. Every graphic that labels
something as TESS takes its default from here, so changing a value here
changes it everywhere.

>>> from transitprimer import tess
>>> tess.PIXEL_SCALE_ARCSEC
21.1
"""

#: Angular size of one TESS pixel, in arcseconds.
PIXEL_SCALE_ARCSEC = 21.1

#: Width of the sky seen by one TESS camera, in degrees.
CAMERA_FIELD_DEG = 24

#: How far from a target, in arcminutes, nearby stars are routinely checked as
#: the possible source of a transit signal. This is a convention of the
#: follow-up programme, not a property of the instrument.
NEB_SEARCH_RADIUS_ARCMIN = 2.5

#: Length of one TESS observing sector, in days.
SECTOR_DAYS = 27.4

#: Time between successive measurements at TESS's 2-minute cadence, in seconds.
CADENCE_S = 120

#: Centre of the TESS bandpass, in nanometres.
BAND_CENTRE_NM = 786.5

#: Scatter of one 2-minute measurement of a bright star, in parts per million,
#: measured from 100 consecutive cadences of HD 209458 (TESS magnitude
#: ``REFERENCE_TMAG``). The noise for any other star follows by scaling photon
#: noise with its TESS magnitude.
REFERENCE_NOISE_PPM = 300

#: TESS magnitude of the star behind ``REFERENCE_NOISE_PPM``.
REFERENCE_TMAG = 7.1274
