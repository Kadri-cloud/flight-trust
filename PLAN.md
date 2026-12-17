# Project plan: one flight-model codebase, three papers

Dec 16, 2026 · @Quantum

## What this plan delivers

One public code repository and three papers by mid-March 2027. Each project builds on the one before it.

| Project | Question it answers | Submit to | Deadline |
| --- | --- | --- | --- |
| 1. Fly it in simulation | Can a tiny learned model fly a simulated quadrotor as well as a classical controller? | arXiv, then ICUAS 2027 | 5 February 2027 |
| 2. Does the bound hold? | When does a statistical alarm on that model keep its promise, and when does it break? | arXiv, then IROS 2027 | 1 March 2027 |
| 3. Flight log to safety claim | Can flight logs be turned into evidence for a safety case? | arXiv, then a SAFECOMP 2027 workshop in York | Call not open yet. In 2024 the workshop closed in early May |

Projects 1 and 2 are the must-do pair. Project 3 is desk work that a co-author can lead in parallel.

## Rules for all three projects

1. **One repository, public from day one.** Reviewers said they will clone it and run it.
2. **Every number in a paper comes from one command.** Fixed seeds, settings in config files, one `make` target per figure.
3. **Report what breaks.** Negative results stay in the paper.
4. **Say reimplementation, not replication,** unless your numbers match the original paper.
5. **Write half a page after every step** in `notes/`, in your own words: what you did, the equations, what surprised you. Interviewers will ask you to explain it at a whiteboard.
6. **Name every author and what each one did** in `CONTRIBUTIONS.md`.
7. **Never skip a Done-when check.**

## Setup (days 1 and 2)

1. Create the repository `flight-trust` with these folders: `sim/`, `models/`, `control/`, `monitor/`, `assurance/`, `configs/`, `experiments/`, `paper1/`, `paper2/`, `paper3/`, `notes/`, `tests/`.
2. Use Python 3.11 with PyTorch, NumPy, SciPy, pandas, Matplotlib and pytest. Pin the versions in `requirements.txt`.
3. Add a `Makefile` with `make test`, `make data`, `make train` and `make figs`.
4. Ask a Cranfield co-author to endorse you on arXiv for the robotics category. First-time submitters have needed an endorsement since January 2026.
5. Read five papers and write five lines on each in `notes/`: SkyJEPA (arXiv 2606.23444), TD-MPC2 (2310.16828), UNISafe (2505.00779), Feldman et al. on conformal flight monitoring (2511.20811) and AMLAS (2102.01564).

- [ ] **Done when:** `make test` passes, and the five reading notes exist.

## Project 1: fly it in simulation

**Goal.** Train a tiny model of how a quadrotor moves, fly a simulated quadrotor with it, and compare it honestly with a classical controller.

### Step 1.1: Write the target table

From the SkyJEPA paper, copy into `notes/target.md` its state and action definitions, model size, training data size, control rate, tasks and reported errors. These are the numbers you try to match.

- [ ] **Done when:** the table is filled in and every number has a page reference.

### Step 1.2: Build the simulator

Write `sim/quad.py`, a rigid-body quadrotor.

- **State:** position (3), velocity (3), rotation matrix (9) and body rates (3), which makes 18 numbers.
- **Action:** four motor thrusts.
- **Timing:** integrate with a fourth-order Runge-Kutta step at 500 Hz, and control at 100 Hz.
- **Parameters in a config file:** mass, inertia, arm length, thrust and drag coefficients.
- **Switches for later tests:** wind force, extra payload, thrust loss in one motor, sensor noise and sensor dropout.

**Speed.** Write the simulator, and later the predictive controller, in PyTorch so that one call advances many flights at once. Project 2 needs tens of thousands of flights, and flying them one at a time is too slow.

- [ ] **Done when:** tests pass for hover at thrust equal to weight, free fall matching g·t²/2, bounded energy with zero drag, and a rotation matrix that stays orthonormal.

### Step 1.3: Build the classical controllers

- `control/pid.py`: a cascaded position and attitude controller.
- `control/mppi.py`: a sampling-based predictive controller that uses the exact simulator equations with nominal parameters as its model.

* [ ] **Done when:** both track hover, a circle and a figure-of-eight with a root-mean-square position error under 0.1 m in nominal conditions.

### Step 1.4: Generate the data

- Fly 5,000 simulated flights of 10 seconds each, tracking random smooth paths with small random pushes on the actions.
- Randomise mass, inertia and thrust coefficients for every flight, starting at plus or minus 30%.
- Split by flight, never by time step: 80% train, 10% validation, 10% test.

* [ ] **Done when:** a script prints the data ranges, and three random flights look right when plotted.

### Step 1.5: Train model U, with no physics inside

- A small recurrent network reads the last 10 states and actions and predicts the change in state.
- Keep it under 50,000 parameters.
- Train on rollouts of 50 steps, feeding its own predictions back in.
- Measure rotation error as an angle, and normalise all inputs.

* [ ] **Done when:** validation error stops falling and the training curve is saved.

### Step 1.6: Train model P, with physics inside

- Same size and same data as model U.
- The rigid-body equations with nominal parameters do most of the work.
- The network predicts only the leftover linear and angular acceleration.
- After every step, project the rotation back onto a valid rotation matrix.

* [ ] **Done when:** model P trains without diverging on rollouts of 2 seconds.

### Step 1.7: Test prediction

- Compare model U, model P and the nominal physics with no learning.
- Report open-loop error at 0.5, 1 and 2 seconds on the test flights.
- Draw a data-efficiency curve by training on 100, 300, 1,000 and 3,000 flights.
- Use five random seeds for every setting.

* [ ] **Done when:** `make fig-pred` produces the table and both figures.

### Step 1.8: Test control

- Run the predictive controller with model U, with model P and with the nominal physics. Keep the cascaded controller as a reference.
- Tasks: hover, circle and figure-of-eight.
- Conditions: nominal, 30% extra payload, and a steady 3 m/s wind. The controller is not told about the payload or the wind.
- Do 20 runs per case.
- Report position error, crash rate and computing time per control step on a laptop.

* [ ] **Done when:** `make fig-control` produces one results table for all cases.

### Step 1.9: Check in a second simulator

Run the trained models, with no retraining, in an independent simulator such as gym-pybullet-drones. If it does not install within half a day, use a second version of your own simulator with a different drag model, and say so in the paper.

- [ ] **Done when:** the paper has one table showing the drop in performance between simulators.

### Step 1.10 (stretch): the SkyJEPA-style latent model

Only after models U and P work, build the latent version the paper describes and add it to both tests.

### Step 1.11: Write paper 1

Use the conference template and check its page limit. Include the dynamics equations, the residual model, the loss, the controller, all results, and a limits section that says the work is simulation only.

- [ ] **Done when:** a co-author has reproduced one figure from a clean clone of the repository.

**Gate on 29 January.** Post the paper to arXiv whatever the result. Submit to ICUAS only if every comparison is complete and clean.

## Project 2: does the bound hold?

**Goal.** Build an alarm that warns before the learned model fails, give it a stated limit on missed failures, and then find out where that limit stops being true.

### Step 2.1: Define the words first

Write these in `notes/definitions.md` before any code.

- **Failure:** position error above 0.5 m for 0.2 seconds, or a crash.
- **Failed flight:** a flight with at least one failure.
- **Alarm:** the monitor’s score goes above its threshold.
- **Miss:** a failed flight with no alarm at least 0.3 seconds before the failure.
- **False alarm:** an alarm in a flight that does not fail.

* [ ] **Done when:** a script labels any flight with these five words.

### Step 2.2: Build the scores

- Train five copies of model P with different random seeds.
- **Score 1, prediction error:** what the model predicted 0.2 seconds ago, minus what the aircraft then did, scaled per state.
- **Score 2, disagreement:** how far the five copies disagree about the next 0.2 seconds.
- Smooth each score with the maximum over the last 10 steps.
- The score of a whole flight is its highest value up to 0.3 seconds before the failure, so that it matches the definition of a miss. For a flight with no failure, use the highest value of the whole flight.

* [ ] **Done when:** one plot shows both scores rising before a failure in an example flight.

### Step 2.3: Calibrate the threshold

Work at the level of whole flights. Flights can be treated as exchangeable draws, but time steps inside one flight cannot.

- Pick a target miss rate, called alpha. Use 0.05 and 0.10.
- Collect at least 200 failed flights from the calibration conditions. Choose conditions hard enough that about one flight in five fails. If failures are rarer than that, make the conditions harder and write down what you chose.
- Sort their flight scores from lowest to highest.
- Set the threshold at the k-th lowest score, where k is alpha times (n + 1), rounded down.
- The promise: a new failed flight from the same conditions scores above the threshold with probability at least 1 minus alpha.
- This promise covers misses only. Measure the false-alarm rate on normal flights and report it.

* [ ] **Done when:** the three-line proof of the promise is in `notes/`, written in your own words.

### Step 2.4: Check the promise where it should hold

- Test on 1,000 new failed flights from the same conditions.
- The measured miss rate should be at or below alpha, within sampling error.
- Repeat with 20 different calibration sets and show the spread.

* [ ] **Done when:** the miss rate sits at or below alpha. If it does not, there is a bug. Fix it before anything else.

### Step 2.5: Break it on purpose

This is the heart of the paper.

- Calibrate on failures caused by wind alone, at the strengths you chose in Step 2.3.
- Test on stronger wind, sudden payload changes, one motor at 70% thrust, sensor dropout, and mixes of these.
- Use several severity levels for each.
- Plot the measured miss rate against alpha for every case.

* [ ] **Done when:** one figure shows where the promise holds and where it breaks.

### Step 2.6: Try the repairs

- Calibrate on a wide random mix of conditions.
- Weighted conformal prediction, with weights from a classifier that tells calibration flights from test flights.
- Adaptive conformal inference, which adjusts the threshold from flight to flight.
- A stricter alpha.

* [ ] **Done when:** a table shows which repairs restore the promise, and what each costs in false alarms.

### Step 2.7: Close the loop with a fallback

When the alarm fires, switch from the learned-model controller to the cascaded controller. Measure crash rate, tracking error and warning time, with and without the monitor, across all the test conditions.

- [ ] **Done when:** one figure compares crash rates with and without the monitor.

### Step 2.8: Measure the cost and release the data

- Report computing time per step for the five models and the scores.
- Publish every flight with its labels, conditions, failure time and scores, plus a one-page description of the dataset.

* [ ] **Done when:** the dataset downloads and loads with one command.

### Step 2.9 (stretch): one real flight

Log a small indoor quadrotor flying hover and circles, then run the model and the monitor on the logs afterwards. Even 20 minutes of real data answers the most common reviewer complaint.

### Step 2.10: Write paper 2

Use the IROS template and check its page limit. It must contain a formal problem statement, the assumptions behind the promise, the short proof, every result, and a limits section.

- [ ] **Done when:** a co-author has checked the proof and reproduced the main figure.

**Gate on 22 February.** Submit to IROS only if Steps 2.4 to 2.7 are complete. Otherwise post to arXiv and aim for a workshop.

## Project 3: from flight log to safety claim

**Goal.** Show, on a small example, how flight logs become evidence for the claims of a safety case. A co-author can lead this while you run Project 2.

### Step 3.1: Describe the system on one page

Name the aircraft, the learned function (model P inside the predictive controller), the monitor, the fallback, and the limits it may fly in: maximum wind, payload and speed.

- [ ] **Done when:** the page is in `assurance/system.md` and both co-authors agree with it.

### Step 3.2: Write the safety case

- Use Goal Structuring Notation: goals, strategies, evidence and context.
- Store it as a text file, `assurance/case.yaml`, where each node has an id, a type, its text, its parent and the evidence it needs.
- Top goal: the learned flight function is acceptably safe inside the stated limits.
- Follow the AMLAS stages: scope, requirements, data, model learning, verification and deployment.
- Aim for 20 to 30 nodes, and draw the case as a picture with Graphviz.

* [ ] **Done when:** every lowest-level goal names the evidence that would support it.

### Step 3.3: Turn a flight into an evidence record

Write `assurance/evidence.py`. It reads one flight log and writes one small JSON record.

- **Fields:** flight id, conditions, time inside the limits, highest monitor score, alarms, whether the fallback was used, failure or not, and the version of the code and model.
- **Two input formats:** the simulated logs from Project 2, and real PX4 flight logs read with the `pyulog` library, to show the tool handles a real format.

* [ ] **Done when:** the script turns 1,000 simulated flights and 10 public PX4 logs into records with no errors.

### Step 3.4: Link records to claims and count

Write `assurance/update.py`.

- Map each record field to the claim ids it supports or contradicts.
- For each claim, count supporting and contradicting flights, and compute an upper limit on the failure rate with the Clopper-Pearson method.
- Mark a claim as stale when new flights fall outside the conditions its evidence came from.

* [ ] **Done when:** one command prints a status line for every claim.

### Step 3.5: Test a change

Retrain the model, or raise the payload limit. Show which claims the tool marks as stale, and how many new flights are needed to earn each one back.

- [ ] **Done when:** a before-and-after table is saved.

### Step 3.6: Write the gap map

Make one table with a row per claim: the evidence you have, what the approval methods ask for (the SORA safety objectives, the EASA learning-assurance objectives and AMLAS), and the gap between them.

- [ ] **Done when:** every row cites the document and section it relies on.

### Step 3.7: Write paper 3

Use the Springer LNCS template. Earlier SAFECOMP workshop calls asked for 6 to 12 pages.

- [ ] **Done when:** the paper is on arXiv and you have checked whether the 2027 workshop call is open.

## Calendar

The plan runs for 13 weeks from 17 December 2026. Each week ends with something you can show. The calendar assumes about 20 to 25 hours of work a week.

| Week | Dates | Do | Show at the end of the week |
| --- | --- | --- | --- |
| 1 | 17 to 23 Dec | Setup, Steps 1.1 to 1.3 | Both classical controllers fly all three paths |
| 2 | 24 to 30 Dec | Steps 1.4 and 1.5 | Model U trains |
| 3 | 31 Dec to 6 Jan | Steps 1.6 and 1.7 | Prediction table and figures |
| 4 | 7 to 13 Jan | Step 1.8. The York application is due Jan 11, 2027 at 12 noon | Control results table |
| 5 | 14 to 20 Jan | Step 1.9, start writing paper 1 | Second-simulator table |
| 6 | 21 to 27 Jan | Finish paper 1 | Draft read by a co-author |
| 7 | 28 Jan to 3 Feb | Gate on 29 January. Post paper 1 to arXiv. ICUAS closes Feb 5, 2027. Start Steps 2.1, 2.2 and 3.1 | Paper 1 public |
| 8 | 4 to 10 Feb | Steps 2.3 and 2.4 | The promise holds where it should |
| 9 | 11 to 17 Feb | Steps 2.5 and 2.6 | The figure showing where it breaks |
| 10 | 18 to 24 Feb | Steps 2.7 and 2.8, write paper 2. Gate on 22 February | Draft of paper 2 |
| 11 | 25 Feb to 1 Mar | Finish paper 2, post to arXiv. IROS closes Mar 1, 2027 | Paper 2 public |
| 12 and 13 | 2 to 15 Mar | Steps 3.2 to 3.7 | Paper 3 on arXiv |

## How to run this with Claude Code

1. Download this document as Markdown and save it as `PLAN.md` in the root of the repository.
2. Work on one step per session, in order. Tick its box here when it is done, then commit.
3. Start every session with this message:

```
Read PLAN.md. We are on Step X.Y. Do only this step.
Write the tests first. Explain each equation before you code it.
Stop when the Done-when check passes, and show me the evidence.
Do not change any Done-when check.
```

4. After each step, write your half page in `notes/` yourself. Do not let the tool write it for you.

**Model setting.** Use Opus as the main model and set Fable as its advisor with `/advisor fable`. Switch to Fable with `/model fable` for the hardest parts: Steps 2.3 to 2.6, any training run that will not converge, and the review of each paper draft.

**Sessions.** Run Projects 1 and 2 in one session at a time, because each step depends on the last and you must understand each one. Project 3 can run in its own session, since it lives in its own folder.

## What to cut first if time runs short

1. Step 1.10, the latent model.
2. Step 1.9, the second simulator.
3. Project 3, which can wait until April.
4. The ICUAS submission. Keep the arXiv post.

**Never cut** the simulator tests in Step 1.2, the check in Step 2.4, or the limits section of each paper.
