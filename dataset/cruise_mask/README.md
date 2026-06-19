# Released CPM-N-CMAPSS Mask

`common_altitude_cruise_mask.h5` is the released CPM-N-CMAPSS
(Cruising-Period Mask for N-CMAPSS) artifact used by the public CruiseBench
training scripts.

The released file contains 7473 cycle rows and 7053 accepted cruising-period cycles
across DS01--DS07, DS08a-009, and DS08c-008.

The file contains cycle-local intervals only:

- `/cycles`: one row per dataset/split/unit/cycle
- `/cycle_columns`: field names for `/cycles`
- `/detector_parameters`: `common_altitude` method settings
- `/skipped`: dataset/split pairs skipped during export

Intervals are stored as inclusive cycle-local sample indices. The raw N-CMAPSS
HDF5 arrays are not redistributed here.
