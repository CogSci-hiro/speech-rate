"""Accepted-paper v1 reproduction entry point.

The historical pre-review workflow remains at workflow/Snakefile and is not
parsed here.  Copy config/reproducibility.example.yaml to the ignored local
config below before running this workflow.
"""

configfile: "config/reproducibility.local.yaml"

include: "workflow/rules/reproduce_v1.smk"
