# modelwright-classroom

A Modelwright plugin with the **classroom** (the Classroom screen), a course in a project:

- **Assignments** with a brief, a due date, a GPU quota, a metric with its baseline, and a starter bundle.
- **Students:** enrolled by the instructor (a maintainer of the project) or by their first submission.
- **Submissions** link a student to a run of the project, whose metric is read from its training step, and to the model.
- **Progress and results:** who has started and handed in, and the final metrics, best first.
- **Bundles:** a finished export published to the course.

This was part of the platform before this plugin. Courses and submissions are in the platform's database: they are kept
while the plugin is not installed and are there again once it is.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-classroom   # with the other extras you use
```

In Docker: `PLUGINS="classroom"` (Compose installs it by default).
