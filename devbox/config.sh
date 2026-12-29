#!/bin/bash
# Devbox configuration: everything that differs between clusters lives here, and
# nothing else in devbox/ has a cluster name or an absolute path in it.
#
# Sourced by both devbox.sh (the job) and devbox-up (the launcher), so the
# self-chaining job submits its successor with exactly the flags you launched
# with. Override any DEVBOX_* value from the environment without editing this
# file: `DEVBOX_SLOTS="1 2" devbox-up`.

# --- which cluster are we on? -------------------------------------------------
# CC_CLUSTER is set on every Alliance cluster (fir, narval, rorqual, ...).
# SLURM_CLUSTER_NAME only exists inside a job, so scontrol is the better
# fallback; the hostname strip is a last resort for a site with neither.
# Every expansion here is ${VAR:-} guarded: this file is sourced by devbox-up,
# which runs under `set -u`, and an unguarded $CC_CLUSTER on a non-Alliance
# cluster aborts the function mid-way. That failed quietly the first time and
# resolved the cluster to the empty string, which would have created a VS Code
# tunnel named "-dev".
devbox_cluster() {
    [ -n "${DEVBOX_CLUSTER:-}" ] && { printf '%s\n' "$DEVBOX_CLUSTER"; return; }
    local n
    n=$(scontrol show config 2>/dev/null | awk '/^ClusterName/{print $3; exit}')
    # Tidewater's site profile exports CC_CLUSTER=killarney ("pretend we're
    # another Vector cluster", /etc/profile.d/zz-50-modules-cvmfs-alliance.sh),
    # so trusting it would hand this box killarney's stanza -- its account, its
    # /project root -- and killarney's tunnel name and state directory. Matched
    # by name rather than "Slurm's name wins whenever they differ": that rule
    # would rename the box on any Alliance cluster whose ClusterName is not
    # spelled exactly like its CC_CLUSTER, stranding its pinned conversations,
    # and none of those could be checked from here.
    [ "$n" = tidewater ] && { printf '%s\n' "$n"; return; }
    [ -n "${CC_CLUSTER:-}" ]     && { printf '%s\n' "$CC_CLUSTER"; return; }
    # "slurm" is slurm.conf's compiled-in default, not a name anyone chose: a
    # site that never set ClusterName reports it (CHAI does), and taking it at
    # face value would name the tunnel "slurm-dev" and key the state directory
    # on a string every such site shares. Treat it as unset, like "(null)".
    case "$n" in ''|'(null)'|slurm|cluster|linux) n= ;; esac
    [ -n "$n" ] && { printf '%s\n' "$n"; return; }
    case "${SLURM_CLUSTER_NAME:-}" in
        ''|slurm|cluster|linux) ;;
        *) printf '%s\n' "$SLURM_CLUSTER_NAME"; return ;;
    esac
    # The DNS domain before the hostname: it is identical on the login node and
    # on every compute node, which `hostname -s` is not. Falling straight to the
    # hostname would resolve to "rnn" on the login node and "ppo"/"gan"/... in a
    # job, i.e. a different tunnel name, state directory and set of pinned
    # conversations on every node hop.
    local d
    d=$(hostname -d 2>/dev/null | cut -d. -f1)
    [ -n "$d" ] && { printf '%s\n' "$d"; return; }
    hostname -s | sed 's/[0-9]*$//'
}
DEVBOX_CLUSTER="$(devbox_cluster)"
[ -n "$DEVBOX_CLUSTER" ] || { echo "config.sh: could not determine the cluster name; set DEVBOX_CLUSTER" >&2; return 1 2>/dev/null || exit 1; }

# --- per-cluster overrides ----------------------------------------------------
# Runs BEFORE the portable defaults below, so precedence is
#   environment  >  this stanza  >  portable default
# and every assignment here must be ${VAR:-...} to keep the environment on top.
# It used to run after, which meant a stanza could only ever set a value the
# defaults had left empty: DEVBOX_ROOT and DEVBOX_ADD_DIRS were already non-empty
# by then, so `DEVBOX_ROOT="${DEVBOX_ROOT:-/some/path}"` silently did nothing and
# the box came up rooted at the default.
#
# Add a stanza when a cluster needs something the defaults get wrong.
# Keep it to the few things that genuinely differ -- if you find yourself adding
# logic here, it probably belongs in devbox.sh guarded by a capability test
# instead of a cluster name.
case "$DEVBOX_CLUSTER" in
    fir)
        # Account arrives via SBATCH_ACCOUNT (def-gigor). Slurm resolves the
        # _cpu/_gpu suffix itself, and the partition routes on --time, so
        # nothing to set. sbatch from /home works here.
        :
        ;;
    nibi)
        # Two accounts, and $SBATCH_ACCOUNT (set by the site profile) holds the
        # wrong one for this job: rrg-gigor is a GPU-only RAC -- its only
        # association is rrg-gigor_gpu, and a CPU-only submit is rejected with
        # "You are not a member of the specified account" (verified 2026-10-05
        # with --test-only). The devbox has no GPU, so it runs on def-gigor.
        # Partitions route on --time, and sbatch from /home works.
        DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-def-gigor}"
        # codex is not installed here yet.
        DEVBOX_CODEX="${DEVBOX_CODEX:-0}"
        ;;
    tamia)
        # No SBATCH_ACCOUNT in the environment, and aip-gigor is the only
        # association. A CPU-only submit routes itself to cpubase_bycore_*
        # on --time (verified 2026-10-14 with --test-only), but nothing here
        # runs longer than 1 day, so the chain hops daily.
        DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-aip-gigor}"
        DEVBOX_TIME="${DEVBOX_TIME:-1-00:00:00}"
        # Compute nodes have no direct internet. The site's own squid (what
        # `module load httpproxy/1.0` sets) does pass the Anthropic API and
        # the VS Code tunnel relay: a tunnel run in a CPU job served a vscode.dev
        # client, server download included (verified 2026-10-14 from tc11101).
        DEVBOX_HTTP_PROXY="${DEVBOX_HTTP_PROXY:-http://squid.tamia.ecpia.ca:3128}"
        DEVBOX_NO_PROXY="${DEVBOX_NO_PROXY:-tamia.ecpia.ca,localhost,127.0.0.1}"
        # Home is 25 GB here; the work lives in scratch.
        DEVBOX_ADD_DIRS="${DEVBOX_ADD_DIRS:-$HOME ${SCRATCH:-/scratch/e/$USER}}"
        # codex is not installed here yet.
        DEVBOX_CODEX="${DEVBOX_CODEX:-0}"
        ;;
    killarney)
        # sbatch is rejected from /home on this cluster: the check is on the
        # submitting *directory*, not on where the script lives, so submitting
        # from scratch with the script still in ~/slurm-utils works (verified
        # 2026-09-15 with --test-only from both).
        DEVBOX_SUBMIT_DIR="${DEVBOX_SUBMIT_DIR:-${SCRATCH:-$HOME}}"
        # No SBATCH_ACCOUNT in the environment here, and Killarney does not
        # resolve a default, so the account has to be named.
        DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-aip-gigor}"
        # The root was the project repo until 2026-11-17, when every cluster
        # moved to $HOME (the slots' conversations follow -- migrate_root in
        # devbox.sh). The repo and $SCRATCH come in via --add-dir.
        DEVBOX_ADD_DIRS="${DEVBOX_ADD_DIRS:-$HOME /project/6101830/eop/unlearning-reward-hacking ${SCRATCH:-/scratch/$USER}}"
        ;;
    ist|chai)
        # CHAI (UC Berkeley). Matched under both labels on purpose: the name is
        # derived from the ist.berkeley.edu domain and then normalised to the
        # lab's name below, so a re-source of this file -- devbox.sh and
        # active-project both do it -- arrives with DEVBOX_CLUSTER already
        # "chai" and must still pick up the rest of the stanza.
        DEVBOX_CLUSTER=chai

        # $HOME IS NODE-LOCAL HERE. rnn's /home/eop and ppo's /home/eop are
        # different disks (verified: different fs, and ppo's copy has no claude
        # binary, no ~/.claude.json and so no workspace trust and no
        # conversation history). /nas/ucb is the only filesystem mounted on
        # every node, and binaries do execute from it (verified). So every
        # durable path below points there rather than at $HOME.
        #
        # rnn's / is also 100% full with ~1.6 GB free on a 30 GB quota, so a
        # $HOME-based box would be fragile even without the node-hop problem.
        DEVBOX_CONFIG_HOME="${DEVBOX_CONFIG_HOME:-/nas/ucb/eop}"
        DEVBOX_STATE="${DEVBOX_STATE:-/nas/ucb/eop/.devbox/chai}"
        # Logs on the 60-day bulk share: they are disposable, the tunnel log is
        # the one file here that can reach tens of MB, and neither belongs on a
        # backed-up share.
        DEVBOX_LOG_DIR="${DEVBOX_LOG_DIR:-/nas/ttl=60d/eop/logs}"
        # Fallback working directory only -- the agents start in the active
        # project (see devbox.sh). This is where they land when none is set.
        # NOT the $HOME default every other cluster uses: $HOME is node-local
        # and nearly full here, so the root stays on /nas.
        DEVBOX_ROOT="${DEVBOX_ROOT:-/nas/ucb/eop/slurm-utils}"
        # $HOME is per-node and small but still worth reaching; /nas/ucb/eop is
        # the real home here and /nas/ttl=60d/eop is this site's scratch.
        DEVBOX_ADD_DIRS="${DEVBOX_ADD_DIRS:-$HOME /nas/ucb/eop /nas/ttl=60d/eop}"
        DEVBOX_CLAUDE_BIN="${DEVBOX_CLAUDE_BIN:-/nas/ucb/eop/.local/bin/claude}"
        DEVBOX_CODE_BIN="${DEVBOX_CODE_BIN:-/nas/ucb/eop/bin/code}"
        DEVBOX_CODEX_BIN="${DEVBOX_CODEX_BIN:-/nas/ucb/eop/.local/bin/codex}"
        # rnn is a "wild west" box: it is the Slurm submit node but is NOT part
        # of the Slurm cluster's compute, so hosting the devbox there costs no
        # allocation and competes with no queued job. It also has no walltime,
        # which is the whole reason the job chains itself elsewhere.
        DEVBOX_LOCAL="${DEVBOX_LOCAL:-1}"
        # Used only when DEVBOX_LOCAL=0, i.e. the fallback for when rnn is
        # wedged or full. Slurm resolves no default account here.
        DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-chai}"
        DEVBOX_PARTITION="${DEVBOX_PARTITION:-main}"
        ;;
    tidewater)
        # Vector's B200 cluster. The box runs on the LOGIN node, not in a job:
        # there is no CPU-only partition and billing is MAX_TRES with one CPU
        # weighted at 1/14 of a B200 (verified 2026-11-24: a 1-CPU job billed
        # 1521, a GPU is 21300), so even a 1-CPU box would draw ~12 GPU-h a
        # week from humanpref-igor's fair share. The login node caps each user
        # at 4 CPUs / 12 GB (systemd user slice) and logind does not kill
        # processes at logout, so the box survives the ssh session. It pins
        # itself to the login node it was started on (tlogin01 or tlogin02,
        # with no ssh between them), so attach from that one.
        DEVBOX_LOCAL="${DEVBOX_LOCAL:-1}"
        # The VS Code server is the heavy part of the box, and on a shared
        # login node it should not idle all day: `devbox-up tunnel start`.
        DEVBOX_TUNNEL="${DEVBOX_TUNNEL:-0}"
        # Not installed here.
        DEVBOX_CODEX="${DEVBOX_CODEX:-0}"
        # The root is the group's shared project tree, where the repos live,
        # not $HOME: /project is a directory sbatch accepts (it rejects any
        # submit from /home), so an agent never needs a `cd /scratch` first.
        DEVBOX_ROOT="${DEVBOX_ROOT:-/project/humanpref-igor/shared}"
        # $HOME spelled physically: it is /h/eop, /h is a symlink to /home, and
        # claude keys history and trust by the resolved path (~/.claude/projects
        # has -home-eop, never -h-eop).
        DEVBOX_ADD_DIRS="${DEVBOX_ADD_DIRS:-$(cd "$HOME" 2>/dev/null && pwd -P) ${SCRATCH:-/scratch/$USER}}"
        # Used only with DEVBOX_LOCAL=0. sbatch is rejected from /home (the
        # check is on the submitting directory), there is no SBATCH_ACCOUNT,
        # and the 3-day walltime routes to b200_b2 on its own.
        DEVBOX_SUBMIT_DIR="${DEVBOX_SUBMIT_DIR:-${SCRATCH:-/scratch/$USER}}"
        DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-humanpref-igor}"
        DEVBOX_CPUS="${DEVBOX_CPUS:-1}"
        # Six sessions share that 12 GB with the VS Code server; an idle one
        # holds about 0.2 GB (measured 2026-12-29).
        DEVBOX_SLOTS="${DEVBOX_SLOTS:-1 2 3 4 5 6}"
        ;;
    *)
        # Unknown cluster: the defaults are the portable ones. If the first
        # `devbox-up` fails, the flag it rejects is the thing to add above.
        :
        ;;
esac


# --- portable defaults (filled in only where neither the environment nor the
# cluster stanza above set a value) --------------------------------------------------------
DEVBOX_JOB_NAME="${DEVBOX_JOB_NAME:-claude-dev}"
DEVBOX_SLOTS="${DEVBOX_SLOTS:-1 2 3}"   # one Claude session per slot; add a 4 for a fourth
DEVBOX_CPUS="${DEVBOX_CPUS:-2}"
DEVBOX_MEM="${DEVBOX_MEM:-6G}"
DEVBOX_TIME="${DEVBOX_TIME:-3-00:00:00}"
DEVBOX_AUTOCOMPACT="${DEVBOX_AUTOCOMPACT:-500k}"

# Update claude/codex/code before launching them. This happens in devbox-up on
# the SUBMIT node, never inside the job -- see update_binaries there. 0 disables
# it (pin a version by turning this off; nothing here can express "2.1.278").
DEVBOX_UPDATE="${DEVBOX_UPDATE:-1}"
# Per-binary cap. Generous, because it is a download, but bounded: an update
# that hangs must not hold up the box indefinitely.
DEVBOX_UPDATE_TIMEOUT="${DEVBOX_UPDATE_TIMEOUT:-300}"

# Session root: where the slots start when no active project is set. $HOME, so
# they sit above every repo rather than inside one of them.
#
# (chai is the one exception -- its $HOME is node-local, so its stanza keeps
# the root on /nas.) This used to be forbidden (the default was $HOME/devbox): home-directory
# trust is session-only and never persists, so a home-rooted slot meets the
# trust dialog on every job. But since 2.1.326 every --add-dir asks once per
# session too, so there is a dialog to answer whichever root is chosen, and
# devbox.sh now answers them itself through trust-approve (2026-11-17).
#
# History is keyed to the directory, so a root move would start every slot in
# a new conversation; migrate_root in devbox.sh is what carries them across.
DEVBOX_ROOT="${DEVBOX_ROOT:-$HOME}"

# Extra directories each agent gets via --add-dir, space separated. The root is
# implicit; this is for the trees that live outside it. $HOME is the default
# because that is where work sits on a cluster with a roomy home -- but on a
# site where the repos are in /project and the outputs in /scratch, neither is
# reachable from a $HOME-only list, and an agent that cannot read its own repo
# is useless. A directory that does not exist is skipped rather than passed.
DEVBOX_ADD_DIRS="${DEVBOX_ADD_DIRS:-$HOME}"

# Names: `<cluster>-dev` for the tunnel, `<cluster>-dev-<slot>` for Remote
# Control. Deriving them from the cluster is what makes several clusters usable
# from one account at once -- VS Code tunnel names are globally unique, and two
# boxes both called `dev` would collide and be indistinguishable in the app.
DEVBOX_NAME="${DEVBOX_NAME:-${DEVBOX_CLUSTER}-dev}"

# Per-cluster state (pinned conversation uuids, stop file). Keyed by cluster so
# that a site which shares $HOME between clusters cannot end up resuming the
# same conversation in two places -- two agents on one conversation corrupts it.
DEVBOX_STATE="${DEVBOX_STATE:-$HOME/.devbox/$DEVBOX_CLUSTER}"
DEVBOX_LOG_DIR="${DEVBOX_LOG_DIR:-$HOME/logs}"

# Where the agents' own durable state lives: Claude Code's config, workspace
# trust and conversation history; the VS Code tunnel's GitHub token; codex's
# enrollment. $HOME is right wherever $HOME is shared between the login node
# and the compute nodes, which is the usual case.
#
# Where it is NOT -- a site with node-local homes -- every one of those is
# missing on the other side of a node hop, and the failure is quiet and total:
# no trust (so every slot parks on a dialog), no history (so every --resume
# silently degrades to a fresh --session-id), no tunnel token. Point this at a
# filesystem all the nodes mount and the whole set travels together.
DEVBOX_CONFIG_HOME="${DEVBOX_CONFIG_HOME:-$HOME}"
# CLAUDE_CONFIG_DIR relocates Claude Code's whole config directory INCLUDING
# .claude.json, which holds the trust flags (verified against 2.1.278) -- it is
# not just a cache location, so it is the single variable that has to be right.
DEVBOX_CLAUDE_CONFIG_DIR="${DEVBOX_CLAUDE_CONFIG_DIR:-$DEVBOX_CONFIG_HOME/.claude}"
# ...but it is not a no-op when pointed at the default. Unset, .claude.json is
# ~/.claude.json, a SIBLING of ~/.claude; set -- even to ~/.claude -- it moves
# INSIDE, to ~/.claude/.claude.json. Exporting it unconditionally handed every
# slot on killarney a brand-new empty config: no onboarding, no trust, all three
# parked on the first-run theme picker. So it is exported only when relocated
# (devbox_export_claude_config), and everything that reads .claude.json asks
# DEVBOX_CLAUDE_JSON rather than rebuilding the path.
if [ "$DEVBOX_CLAUDE_CONFIG_DIR" = "$HOME/.claude" ]; then
    DEVBOX_CLAUDE_RELOCATED=0
    DEVBOX_CLAUDE_JSON="$HOME/.claude.json"
else
    DEVBOX_CLAUDE_RELOCATED=1
    DEVBOX_CLAUDE_JSON="$DEVBOX_CLAUDE_CONFIG_DIR/.claude.json"
fi
devbox_export_claude_config() {
    if [ "$DEVBOX_CLAUDE_RELOCATED" = 1 ]; then export CLAUDE_CONFIG_DIR="$DEVBOX_CLAUDE_CONFIG_DIR"
    else unset CLAUDE_CONFIG_DIR; fi
}
DEVBOX_VSCODE_DATA_DIR="${DEVBOX_VSCODE_DATA_DIR:-$DEVBOX_CONFIG_HOME/.vscode-cli}"
DEVBOX_CODEX_HOME="${DEVBOX_CODEX_HOME:-$DEVBOX_CONFIG_HOME/.codex}"

# Binaries. All three are self-contained downloads; see README.md.
DEVBOX_CLAUDE_BIN="${DEVBOX_CLAUDE_BIN:-$HOME/.local/bin/claude}"
DEVBOX_CODE_BIN="${DEVBOX_CODE_BIN:-$HOME/bin/code}"
# codex's own installer symlinks this at ~/.codex/packages/standalone/current,
# which its auto-updater reflows -- so point at the symlink, never at a
# versioned path that the next update invalidates.
DEVBOX_CODEX_BIN="${DEVBOX_CODEX_BIN:-$HOME/.local/bin/codex}"

# Codex remote control: one app-server daemon for the whole box, so sessions
# started from the ChatGPT app run here. Exactly `0` disables it and any other
# value enables it -- tested `!= 0` rather than `= 1` so that DEVBOX_CODEX=true
# or =yes cannot silently mean "off". Unlike the agent slots there is nothing
# per-slot to configure: the daemon is a singleton and the app creates sessions
# inside it.
DEVBOX_CODEX="${DEVBOX_CODEX:-1}"

# VS Code tunnel. 1 starts it with the box (and again whenever the watchdog
# rebuilds the tmux session); 0 leaves it to `devbox-up tunnel start`, for a
# site where an idle VS Code server is a cost worth not paying all day.
DEVBOX_TUNNEL="${DEVBOX_TUNNEL:-1}"
# One log per job, or per host in local mode. Shared by devbox.sh (which
# truncates it) and devbox-tunnel (which writes it), so both must agree.
devbox_tunnel_log() {
    if [ "$DEVBOX_LOCAL" != 0 ]; then printf '%s/tunnel-local-%s.log\n' "$DEVBOX_LOG_DIR" "$(hostname -s)"
    else printf '%s/tunnel-%s.log\n' "$DEVBOX_LOG_DIR" "${SLURM_JOB_ID:-unknown}"; fi
}

# Run the box directly on this machine instead of inside a Slurm job. Anything
# but 0 means local. Use it where the login node is meant to be used directly
# and is not itself Slurm compute: there is then no walltime to escape, so the
# self-chaining -- the reason most of devbox.sh is shaped the way it is -- buys
# nothing, and the job would only add a queue and a node hop. tmux survives the
# ssh session either way; that is not what Slurm was providing.
DEVBOX_LOCAL="${DEVBOX_LOCAL:-0}"

# Where to submit from, and anything else this cluster needs on the sbatch line.
DEVBOX_SUBMIT_DIR="${DEVBOX_SUBMIT_DIR:-$HOME}"
DEVBOX_ACCOUNT="${DEVBOX_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
DEVBOX_PARTITION="${DEVBOX_PARTITION:-}"
DEVBOX_EXTRA_SBATCH="${DEVBOX_EXTRA_SBATCH:-}"

# HTTP(S) proxy for the job, on a site whose compute nodes reach the internet
# only through one. Empty means connect directly. Exported inside the job only,
# so the login node's own traffic is untouched.
DEVBOX_HTTP_PROXY="${DEVBOX_HTTP_PROXY:-}"
DEVBOX_NO_PROXY="${DEVBOX_NO_PROXY:-localhost,127.0.0.1}"

# --- sbatch flags -------------------------------------------------------------
# Printed one per line so callers can read them into an array and keep quoting
# intact. No #SBATCH directives live in devbox.sh: Slurm does not expand $HOME
# in a directive, so an --output path there cannot be portable.
devbox_sbatch_flags() {
    printf '%s\n' \
        "--job-name=$DEVBOX_JOB_NAME" \
        "--time=$DEVBOX_TIME" \
        "--cpus-per-task=$DEVBOX_CPUS" \
        "--mem=$DEVBOX_MEM" \
        "--nodes=1" \
        "--ntasks=1" \
        "--output=$DEVBOX_LOG_DIR/$DEVBOX_JOB_NAME-%j.out"
    [ -n "$DEVBOX_ACCOUNT" ]   && printf '%s\n' "--account=$DEVBOX_ACCOUNT"
    [ -n "$DEVBOX_PARTITION" ] && printf '%s\n' "--partition=$DEVBOX_PARTITION"
    for f in $DEVBOX_EXTRA_SBATCH; do printf '%s\n' "$f"; done
    return 0
}
