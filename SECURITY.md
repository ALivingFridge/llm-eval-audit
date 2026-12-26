# Keep evaluation runs private

The demo replaces the model transport in memory. Real batch commands may
transmit prompts and files, launch an explicitly configured local executable
and write provider responses. Use trusted configurations and endpoints only.
Do not open unknown run directories with write-enabled commands. Isolate
experiments from credentials and unrelated files. Keep data, prompts, local
configs and generated reports outside version control. Review CSV files as
plain text before opening them in spreadsheet software.

An audit may contain paths, identifiers and model names. A matching digest
does not authenticate a jointly modified experiment. For private reports
use a maintainer-approved private channel if available. Never paste sensitive
inputs in public issues.
