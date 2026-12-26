# Phase 8.15 — Contextual-bandit reinforcement learning for ACM

This is a one-step reinforcement-learning baseline for adaptive
modulation and coding. Phase 8.2 provides independently generated
channel realizations with recorded packet outcomes for every
candidate profile; it does not provide measured sequential channel
transitions. A contextual bandit (discount factor zero) is therefore
the appropriate RL formulation. It is not a DQN, PPO, or a claim
of trained temporal control.

## State, actions and reward

The state contains the measured effective SINR bin (10 dB bins,
including negative values) and the exact payload length/sample-rate
context. The receiver probe must be acquired. No nominal simulator
SNR, scenario, group ID, outcome, or partition is a predictor input.
Actions are the available integrated modulation/native-FEC profiles
from the training dataset (up to 90 combinations). Actions are not
added or changed in the Phase 7 transceiver.

A successfully delivered packet earns its offered frame bitrate
divided by the highest available training-profile offered bitrate in
the same context. A failed packet earns -1 by default; the failure
penalty is configurable. Abstention has reward zero. This objective
measures normalized delivered frame bitrate with a failure cost, not
raw symbol rate or absolute wireless throughput.

Each offline training step visits an acquired training group,
selects one previously unreplayed action for that group using an
epsilon-greedy policy, reads the recorded outcome for that action,
and performs the tabular one-step update:

    Q(s,a) <- Q(s,a) + (reward - Q(s,a)) / count(s,a)

Exploration probability 0.2; explore among least-supported available
actions and otherwise choose the highest observed Q (random tie
breaking, fixed seed 42). Unseen actions initially have Q=0.
The default number of replay rounds covers all logged candidate
actions exactly once per acquired training group. Use --rounds
to restrict the replay budget; excess rounds are capped. As a
result, complete replay produces the empirical average reward for
each observed state/action regardless of visitation order. The
support count is the number of distinct training groups, not the
number of repeated visits or a statistical reliability guarantee.

## Frozen inference policy

The portable NumPy model records canonical profile order, state
bin, reward estimates, success counts, independent support,
context quality ranges and selection parameters. JSON loading
validates the feature schema, arm uniqueness, context bounds, and
that Q agrees with the recorded counts/reward definition. No Torch,
external RL framework, or executable deserialization is needed.

At evaluation and inference, no exploration or online updating
takes place. Require an acquired common probe, exact supported
context, supported SINR bin, empirical packet success at least
0.90, at least three independent training groups, and Q>0.
Among eligible profiles select maximum expected reward, with
expected frame goodput, probability, support and profile tie
breakers. If there is no eligible candidate, report an outage.
These empirical rules are uncalibrated, and neither the reward nor
the success estimate establishes reliable RF performance. Candidate
scores with no support are reported as zero with zero support.

## Comparison and files

Re-fit the conventional threshold, Decision Tree and Random Forest
baselines on the exact same training partition, using their previous
default configurations. Evaluate all models on identical validation
and test groups; report throughput, delivery, attempted PER, outage,
candidate predictions and bandit realized group reward. The
subsequent model-comparison/calibration milestone will compare the
complete set of supervised and RL models.

Run in the clean repository root using asdr-ai or asdr-sdr:

    python -m adaptive_sdr.intelligence.rl_acm --input datasets/raw/acm_reference_<stamp>.csv --output results/runs/rl_acm_<stamp>

Output: model.json, report.json and decisions.csv with dataset/model
hashes and source commit. The bandit has no new installation needs
or GPU dependency. All generated results stay in ignored
results/runs directories. It may encode a selected profile through
the existing simulation transmitter but never transmits RF or
explores on hardware. Temporal policies require actual sequential
training data, and over-the-air validation and probability calibration
remain necessary before deployment.

## Local reference smoke benchmark

Same 1,024 trials, 16 candidate profiles and 64 independent
groups as Phase 8.8–8.12: 32 acquired training groups, all 512
logged acquired training group/action outcomes replayed once,
48 populated state/action entries. On ten held-out test groups,
the bandit and all three comparators attempted three and delivered
all three, abstaining on seven. Mean group goodput was 73,846 bps;
attempted-airtime goodput was 246,154 bps. The bandit chose
QPSK/no FEC for those three attempts. This reproduces the previous
reference goodput and does not establish improvement or RF reliability.
The 90-profile reference experiment remains to be run on the user's
personal laptop.
