# roman-solarsys
Containing code and work towards including solar system object flagging into the Roman Calibration Pipeline

## Plans for future development
- Roman I-Sim
  - Implementing persistance
  - Check non-linearity implementation for correctness
  - Expand input catalog to optionally use RA, DEC and proper motion as inputs
    - Wow thing for the end if we have time
  - Merging PR into main
    - Writing Tests and making things play nicely
- Romancal
  - How to save/output resultant (group) DQ array from the RampFitStep
    - Save as optional extension on the datamodel
  - Write StreakFlaggingStep that runs after Rampfit to correct any residual streaks in the images
    - Only run if resultant DQ is saved in RampFitStep
    - Run clustering algorithm on the resultant DQ array to flag regions of the image where steaks occur
    - Generate "cutout" regions (save lower left and upper right coordinates) and save as datamodel extension
    - Flag regions within the L2 DQ array with streak flag (TBD what that is) and DO_NOT_USE (or another flag to indicate higher errors or questionable data quality)
  - Write StreakProductStep that saves the streak product
    - Save streak mask (1 for streak box, 2 for clustering flagged pixels, 0 otherwise)
    - "best" WCS object (the output of TweakReg) (required)
    - Number of unique streaks (required)
    - Pipeline versioning, CRDS context, and procesing datetime (required)
    - Total number of impacted pixels (optional)
    - Vertices of the streak boxes (optional
    - Timing information * (check what is in L1)
    - MA table information * (check whait is in L1)
    - Other helpful information?
    - Save files with no streaks, mark as number = 0 and save mask as None
    - Save with L1 filename, but remove "_uncal" and add "_streak"
    - Make sure to not save the streak extensions into the L2 data products
  - Romancal native steps: DQInit, ..., Rampfit,(StreakFlaggingStep), AssignWCS, Flatfield, photom, source_catalog, tweagreg, (StreakProductStep)
  - Merging PR into main
    - Writing Tests and making things play nicely

## Wishlist item
- Roman I-Sim
  - Improve scene generation to quickly make a large amount of data
    - Keep star/galaxy scene fixed and add an object moving through that scene
