# Security policy

## Scope

inferpass is an offline planning and comparison tool. It does not listen on a
port, does not call external APIs, and does not send telemetry anywhere. The
maintainers consider the following in scope:

- arbitrary code execution caused by parsing a malicious plan file or benchmark
  JSON (YAML deserialization, JSON parsing, SQLite handling);
- path traversal through command-line arguments (`--output`, `--db`, `--file`);
- data leakage through generated reports.

Out of scope: the accuracy of capacity estimates, and anything that requires an
attacker to already control the machine running the tool.

## Reporting

Please do not open a public issue for a vulnerability. Use GitHub's private
reporting:

<https://github.com/fadewalk/inferpass/security/advisories/new>

Include the version, the command, and a minimal input file that reproduces the
problem. Expect an acknowledgement within a few days; this is a side project, so
please be patient.

## Supported versions

The latest release on `main` is supported. There are no maintained backports
before 0.1.0.
