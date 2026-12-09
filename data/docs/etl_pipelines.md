# ETL Pipelines

ETL stands for extract, transform, load. A pipeline extracts data from a source such as a CSV file, an API, or a database, transforms it into a clean and consistent shape, and loads it into a destination such as a SQL table. ELT reverses the last two steps by loading raw data first and transforming it inside the destination.

A transform step might rename columns, convert units, parse dates, remove duplicates, and map values from one coding scheme to another. Field-level mapping documents exactly which source field feeds which destination field. Keeping that mapping in writing makes the pipeline easier to audit and to hand over to someone else.

An incremental load processes only the records that are new or changed since the last run, instead of reloading everything. This makes pipelines faster and cheaper. Pipelines should be idempotent, meaning that running them twice on the same input gives the same result and does not create duplicate rows.
