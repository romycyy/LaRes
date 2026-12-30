---
name: robot-interface
description: Use the state observation and robot tools during exploration.
---

# Robot interface

Read the action order and state slices in TASK.md. Use eureka_status to inspect the remaining budget, eureka_observe to read the current state and eureka_step with actions as a list of 1–32 normalized 20-element rows. Each row advances one step at 60 Hz. Check done, goals and step_id after motion.
