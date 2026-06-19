# Released Cruise Mask

`common_altitude_cruise_mask.h5` is the derived cruise-mask artifact used by the
public CruiseBench training scripts.

The released file contains 7473 cycle rows and 7053 accepted cruise cycles
across DS01--DS07, DS08a-009, and DS08c-008.

The file contains cycle-local intervals only:

- `/cycles`: one row per dataset/split/unit/cycle
- `/cycle_columns`: field names for `/cycles`
- `/detector_parameters`: `common_altitude` detector settings
- `/skipped`: dataset/split pairs skipped during export

Intervals are stored as inclusive cycle-local sample indices. The raw N-CMAPSS
dataset is not redistributed here.
