#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
Author : Arnaud Bouvry <abouvry@uliege.be>
This file is part of the PASE software, and is distributed under the MIT license.

Use this factory to create a 'balanced-tracking' control file (see 'control module').
This file should contain values :
- 0 (for anti-tracking = favor irradiation on crops)
- 1 (for back-tracking = favor irradiation for PV production)

How to use ?
Edit the constants to fit your needs:
- TIMESTAMP_START
- TIMESTAMP_END
- TIMESTEP
- HOUR_START_BACKTRACKING
- HOUR_STOP_BACKTRACKING

And if needed, edit the control_values vector.
"""

import numpy as np
import pandas as pd

DATETIME_FORMAT = '%d-%m-%y %H:%M'

# Define the start and end of the whole time series (inclusive) as well as the timestep
TIMESTAMP_START = '01-01-05 00:00'
TIMESTAMP_END = '31-12-06 23:00'
TIMESTEP = '1h'

timestamps = pd.date_range(TIMESTAMP_START, TIMESTAMP_END, freq=TIMESTEP)

# Create an array containing only zeroes : all timesteps are initially configured for
# anti-tracking
control_values = np.zeros(len(timestamps))

# Select periods that will be set to back-tracking ; by default we propose an example
# where back-tracking is used between hours
HOUR_START_BACKTRACKING = 11  # hour, inclusive
HOUR_STOP_BACKTRACKING = 14  # hour, inclusive

back_tracking_periods = ((HOUR_START_BACKTRACKING <= timestamps.hour)
                         & (timestamps.hour <= HOUR_STOP_BACKTRACKING))
control_values[back_tracking_periods] = 1

# Store the values in a pandas DataFrame and format it
df = pd.DataFrame(control_values, index=timestamps, columns=['Tilt'])
df.index.names = ['Datetime']

df.to_csv('tracking_control_2005-2006.csv', date_format=DATETIME_FORMAT)
