# Sourced by the ACP submit scripts (needs $SCO). acp_no_dup JOB_NAME refuses a submission while a job with the same
# display name is not finished (a second submit of the same job, 12-10: pt-sn4i8g3s). Fails closed: if the job list
# cannot be read, nothing is submitted. ALLOW_DUP=1 skips the check (e.g. a deliberate second copy).
acp_no_dup() {
  [ "${ALLOW_DUP:-0}" = 1 ] && return 0
  local out
  out=$(timeout 90 bash $SCO acp jobs list --workspace-name workspace-whai --page-size 100 -o json 2>/dev/null) \
    || { echo "refused: cannot list ACP jobs, not submitting $1" >&2; return 1; }
  printf '%s' "$out" | python3 -I -c '
import json, sys
name = sys.argv[1]
try:
    jobs = json.load(sys.stdin)
except ValueError:
    sys.exit("refused: ACP job list is not JSON, not submitting " + name)
done = {"SUCCEEDED", "FAILED", "STOPPED", "CANCELED", "CANCELLED", "DELETED"}
live = [j["name"] + " " + str(j.get("state")) for j in jobs if j.get("display_name") == name and j.get("state") not in done]
if live:
    sys.exit("refused: " + name + " is already on ACP (" + ", ".join(live) + "); ALLOW_DUP=1 to submit anyway")
' "$1"
}
