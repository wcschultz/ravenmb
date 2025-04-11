# roman-solarsys
Containing code and work towards including solar system object flagging into the Roman Calibration Pipeline

## Plans for future development
- Roman I-Sim
  - Implementing persistance
  - Expand input catalog to optionally use RA, DEC and proper motion as inputs
  - Check non-linearity implementation for correctness
  - Merging PR into main
    - Writing Tests and making things play nicely
- Romancal
  - How to save/output resultant (group) DQ array from the RampFitStep
    - Save as optional extension on the datamodel
  - Write StreakFlaggingStep that runs after Rampfit to correct any residual streaks in the images
    - Only run if resultant DQ is saved in RampFitStep
    - Run clustering algorithm on the resultant DQ array to flag regions of the image where steaks occur
    - Generate "cutout" regions (coordinates, array) and save as datamodel extension
    - Flag regions within the L2 DQ array with streak flag (TBD what that is) and DO_NOT_USE (or another flag to indicate higher errors or questionable data quality)
  - Write StreakProductStep that saves the streak product
    - L1 resultant "cutout" images
    - "best" WCS object (probably the output of TweakReg)
    - other helpful information
    - Make sure to not save the streak extensions into the L2 data products
  - Romancal native steps: DQInit, ..., Rampfit,(StreakFlaggingStep), AssignWCS, Flatfield, photom, source_catalog, tweagreg, (StreakProductStep)

## Wishlist item
- Roman I-Sim
  - Improve scene generation to quickly make a large amount of data
    - Keep star/galaxy scene fixed and add an object moving through that scene
