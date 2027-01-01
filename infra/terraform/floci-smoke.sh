#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
if ! terraform=$(command -v terraform); then
  echo "terraform not found on PATH." >&2
  exit 1
fi
init_options=()
if [[ -n ${FLOCI_PROVIDER_MIRROR:-} ]]; then
  init_options+=("-plugin-dir=$FLOCI_PROVIDER_MIRROR")
fi

scratch=$(mktemp -d)
container=
holder=
cleanup() {
  exec 3>&- 2>/dev/null || true
  if [[ -n $holder ]]; then
    kill "$holder" 2>/dev/null || true
    wait "$holder" 2>/dev/null || true
  fi
  if [[ -n $container ]]; then
    docker rm -fv "$container" >/dev/null || true
  fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$scratch"/{home,bootstrap,envs/dev,modules/example-bucket}
version=$(env -i PATH="$PATH" HOME="$scratch/home" CHECKPOINT_DISABLE=1 \
  "$terraform" version -json | jq -r .terraform_version)
[[ $version == 1.5.7 ]] || {
  echo "This smoke test requires Terraform 1.5.7 (found $version)." >&2
  exit 1
}
cp "$root"/bootstrap/{main.tf,.terraform.lock.hcl} "$scratch/bootstrap/"
cp "$root"/envs/dev/{*.tf,terraform.tfvars,.terraform.lock.hcl} "$scratch/envs/dev/"
cp "$root"/modules/example-bucket/*.tf "$scratch/modules/example-bucket/"

container=$(docker run -d -p 127.0.0.1::4566 floci/floci:2.8.0)
endpoint="http://$(docker port "$container" 4566/tcp)"
[[ $endpoint =~ ^http://127\.0\.0\.1:[0-9]+$ ]]
floci_version=$(curl -q --noproxy '*' -fsS --retry 15 --retry-all-errors --retry-delay 1 --max-time 5 \
  "$endpoint/_floci/health" | jq -er '.version')
[[ $floci_version == 2.8.0 ]] || {
  echo "This smoke test requires Floci 2.8.0 (found $floci_version)." >&2
  exit 1
}

cat > "$scratch/bootstrap/floci_override.tf" <<EOF
provider "aws" {
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true
  s3_use_path_style           = true
  endpoints {
    s3       = "$endpoint"
    dynamodb = "$endpoint"
    sts      = "$endpoint"
    iam      = "$endpoint"
  }
}
EOF
cp "$scratch/bootstrap/floci_override.tf" "$scratch/envs/dev/"

tf=(env -i PATH="$PATH" HOME="$scratch/home" CHECKPOINT_DISABLE=1
  AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_EC2_METADATA_DISABLED=true
  AWS_ENDPOINT_URL="$endpoint" "$terraform")

bootstrap="$scratch/bootstrap"
dev="$scratch/envs/dev"
"${tf[@]}" -chdir="$bootstrap" init -input=false "${init_options[@]}"
"${tf[@]}" -chdir="$bootstrap" apply -input=false -auto-approve
bucket=$("${tf[@]}" -chdir="$bootstrap" output -raw state_bucket)
table=$("${tf[@]}" -chdir="$bootstrap" output -raw lock_table)
key=envs/dev/terraform.tfstate

cat > "$scratch/backend.hcl" <<EOF
bucket                      = "$bucket"
dynamodb_table              = "$table"
endpoint                    = "$endpoint"
dynamodb_endpoint           = "$endpoint"
sts_endpoint                = "$endpoint"
iam_endpoint                = "$endpoint"
force_path_style            = true
skip_credentials_validation = true
skip_metadata_api_check     = true
EOF
"${tf[@]}" -chdir="$dev" init -input=false -reconfigure -backend-config="$scratch/backend.hcl" "${init_options[@]}"
provider_version=$("${tf[@]}" -chdir="$dev" version -json | jq -er '.provider_selections["registry.terraform.io/hashicorp/aws"]')
[[ $provider_version == 5.100.0 ]] || {
  echo "This smoke test requires hashicorp/aws 5.100.0 (found $provider_version)." >&2
  exit 1
}
"${tf[@]}" -chdir="$dev" apply -input=false -auto-approve
bootstrap_resources=$("${tf[@]}" -chdir="$bootstrap" state list | wc -l | tr -d ' ')
dev_resources=$("${tf[@]}" -chdir="$dev" state list | wc -l | tr -d ' ')

aws_request() {
  local service=$1
  shift
  curl -q --noproxy '*' -fsS --max-time 10 --aws-sigv4 "aws:amz:eu-west-2:$service" --user test:test "$@"
}
item() {
  aws_request dynamodb "$endpoint/" \
    -H 'Content-Type: application/x-amz-json-1.0' -H 'X-Amz-Target: DynamoDB_20120810.GetItem' \
    --data "$(jq -nc --arg table "$table" --arg id "$bucket/$key$1" \
      '{TableName:$table,Key:{LockID:{S:$id}},ConsistentRead:true}')"
}
aws_request s3 "$endpoint/$bucket/$key" -o "$scratch/state.json"
jq -e '.outputs.bucket_id.value == "plato-example-dev"' "$scratch/state.json"
"${tf[@]}" -chdir="$dev" state pull | jq -e '.outputs.bucket_id.value == "plato-example-dev"'
digest=$(item -md5 | jq -er '.Item.Digest.S')
[[ $(md5sum "$scratch/state.json" | cut -d ' ' -f 1) == "$digest" ]]
item '' | jq -e '.Item == null'

mkfifo "$scratch/confirm"
exec 3<>"$scratch/confirm"
"${tf[@]}" -chdir="$dev" apply -no-color -lock-timeout=2s -var=bucket_name=plato-example-lock-test \
  <&3 3>&- > "$scratch/holder.log" 2>&1 &
holder=$!
for ((attempt=0; attempt<150; attempt++)); do
  grep -q 'Enter a value' "$scratch/holder.log" && break
  kill -0 "$holder" 2>/dev/null || break
  sleep 0.1
done
grep -q 'Enter a value' "$scratch/holder.log" || { cat "$scratch/holder.log" >&2; exit 1; }
lock_id=$(item '' | jq -er '.Item.Info.S | fromjson | .ID')
status=0
"${tf[@]}" -chdir="$dev" plan -input=false -no-color -lock-timeout=2s > "$scratch/contender.log" 2>&1 || status=$?
[[ $status == 1 ]]
grep -F 'Error acquiring the state lock' "$scratch/contender.log"
grep -Fq "$lock_id" "$scratch/contender.log"
printf 'no\n' >&3
wait "$holder" || grep -q 'Apply cancelled' "$scratch/holder.log"
holder=
exec 3>&-

item '' | jq -e '.Item == null'
[[ $(item -md5 | jq -er '.Item.Digest.S') == "$digest" ]]
final_status=0
"${tf[@]}" -chdir="$dev" plan -input=false -lock-timeout=2s -detailed-exitcode || final_status=$?
[[ $final_status == 0 ]]
item '' | jq -e '.Item == null' >/dev/null
echo "Summary: floci=$floci_version terraform=$version aws_provider=$provider_version bootstrap_resources=$bootstrap_resources dev_resources=$dev_resources state_md5=$digest holder_lock_id=$lock_id contender_exit=$status final_plan_exit=$final_status"
echo "Floci bootstrap, dev S3 state and digest, lock contention and release, and no-change replan passed."
