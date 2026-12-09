# Data Validation and Quality

Data validation checks that records are complete, consistent, and plausible before anyone uses them. Profiling comes first: for every column it reports the data type, the share of empty cells, the number of distinct values, and the minimum and maximum. Profiling quickly shows columns that are mostly empty or contain mixed types.

Typical checks include required fields that must not be empty, values that must come from an allowed list, numbers that must fall inside a range, and duplicate keys that must not appear twice. Outlier detection flags values far from the rest of a column, for example with the interquartile range rule, which marks values more than 1.5 times the interquartile range beyond the first or third quartile.

Reconciliation compares two sources of the same data, such as a system export and a spreadsheet, and logs each difference. A good pipeline never silently drops a bad row. It records the row, the rule it broke, and the reason, so a person can fix the source data.
