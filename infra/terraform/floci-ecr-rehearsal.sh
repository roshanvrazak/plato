#!/usr/bin/env bash
set -euo pipefail

rehearse_eks=false
rehearse_app=false
if [[ ${1:-} == --eks || ${1:-} == --app ]]; then
  rehearse_eks=true
  if [[ $1 == --app ]]; then
    rehearse_app=true
  fi
  shift
fi
if [[ $# != 2 ]]; then
  echo "Usage: $0 [--eks | --app] <local-gateway-image> <local-ui-image>" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/plato-ecr.XXXXXXXX")
namespace="plato-ecr-${scratch##*.}"
namespace=${namespace,,}
container=
network=
references=()
declare -A published
node="floci-aws-$namespace-eks-plato-rehearsal"
mkdir "$scratch"/{docker,home,terraform}
docker=(env -i PATH="$PATH" HOME="$scratch/home"
  docker --host unix:///var/run/docker.sock --config "$scratch/docker")

cleanup() {
  local status=$?
  local vpc_network
  if [[ -n $container ]]; then
    if ((status != 0)); then
      if [[ $rehearse_eks == true ]] && "${docker[@]}" inspect "$node" >/dev/null 2>&1; then
        "${docker[@]}" exec "$node" kubectl --request-timeout=5s -n plato-pull-check get pods,jobs -o wide >&2 || true
        "${docker[@]}" exec "$node" kubectl --request-timeout=5s -n plato-pull-check get events --sort-by=.metadata.creationTimestamp >&2 || true
      fi
      "${docker[@]}" logs --tail 12 "$container" >&2 || true
    fi
    "${docker[@]}" rm -fv "$container" >/dev/null || true
  fi
  if [[ -n $network ]]; then
    if [[ $rehearse_eks == true ]]; then
      "${docker[@]}" rm -fv "$node" >/dev/null 2>&1 || true
      "${docker[@]}" volume rm "$node" >/dev/null 2>&1 || true
      while IFS= read -r vpc_network; do
        if [[ $vpc_network == "floci-aws-$namespace-vpc-"* ]]; then
          "${docker[@]}" network rm "$vpc_network" >/dev/null || true
        fi
      done < <("${docker[@]}" network ls --filter "name=floci-aws-$namespace-vpc-" --format '{{.Name}}')
    fi
    "${docker[@]}" rm -fv "floci-aws-$namespace-ecr-registry" >/dev/null 2>&1 || true
    "${docker[@]}" volume rm "floci-aws-$namespace-ecr-registry-data" >/dev/null 2>&1 || true
    "${docker[@]}" network rm "$network" >/dev/null || true
  fi
  for reference in "${references[@]}"; do
    "${docker[@]}" image rm "$reference" >/dev/null 2>&1 || true
  done
  rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${docker[@]}" image inspect "$1" "$2" >/dev/null
network=$("${docker[@]}" network create "$namespace")
container=$("${docker[@]}" run -d --network "$network" -p 127.0.0.1::4566 \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -e "FLOCI_DOCKER_RESOURCE_NAMESPACE=$namespace" \
  -e FLOCI_DOCKER_PUBLISHED_PORT_BIND_ADDRESS=127.0.0.1 \
  -e "FLOCI_SERVICES_EKS_DOCKER_NETWORK=$namespace" \
  -e "FLOCI_SERVICES_ECR_DOCKER_NETWORK=$namespace" \
  -e FLOCI_SERVICES_ECR_URI_STYLE=path \
  -e FLOCI_SERVICES_ECR_KEEP_RUNNING_ON_SHUTDOWN=false \
  floci/floci:2.8.0)
address=$("${docker[@]}" port "$container" 4566/tcp)
[[ $address =~ ^127\.0\.0\.1:[0-9]+$ ]]
endpoint="http://$address"
version=$(curl -q --noproxy '*' -fsS --retry 20 --retry-all-errors --retry-delay 1 \
  --max-time 4 "$endpoint/_floci/health" | jq -er '.version')
[[ $version == 2.8.0 ]]

aws_env=(env -i PATH="$PATH" HOME="$scratch/home" AWS_ACCESS_KEY_ID=test
  AWS_SECRET_ACCESS_KEY=test AWS_EC2_METADATA_DISABLED=true AWS_ENDPOINT_URL="$endpoint")
ecr=("${aws_env[@]}" aws --endpoint-url "$endpoint" --region us-east-1 ecr)
tf=("${aws_env[@]}" CHECKPOINT_DISABLE=1 terraform "-chdir=$scratch/terraform")
init_options=()
if [[ -n ${FLOCI_PROVIDER_MIRROR:-} ]]; then
  init_options+=("-plugin-dir=$FLOCI_PROVIDER_MIRROR")
fi
cp "$root/floci-ecr/main.tf" "$scratch/terraform/"
cp "$root/envs/dev/.terraform.lock.hcl" "$scratch/terraform/"
"${tf[@]}" init -input=false -lockfile=readonly "${init_options[@]}"
"${tf[@]}" apply -input=false -auto-approve "-var=floci_endpoint=$endpoint"
repositories=$("${tf[@]}" output -json repository_uris)

"${ecr[@]}" get-login-password | "${docker[@]}" login --username AWS --password-stdin "$address"

publish_and_pull() {
  local name=$1 source=$2 module=$3 uri tagged digest pinned
  uri=$(jq -er --arg name "$name" '.[$name]' <<< "$repositories")
  [[ $uri == "localhost:${address##*:}/"* || $uri == "$address/"* ]]
  [[ ${uri#*/} =~ ^[0-9]{12}/us-east-1/$name$ ]]
  tagged="$address/${uri#*/}:rehearsal"
  references+=("$tagged")
  "${docker[@]}" tag "$source" "$tagged"
  "${docker[@]}" push "$tagged"
  digest=$("${ecr[@]}" describe-images --repository-name "$name" --image-ids imageTag=rehearsal \
    --query 'imageDetails[0].imageDigest' --output text)
  [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]
  "${docker[@]}" image rm "$tagged" >/dev/null
  pinned="${tagged%:*}@$digest"
  references+=("$pinned")
  "${docker[@]}" pull "$pinned"
  "${docker[@]}" image inspect "$pinned" --format '{{json .RepoDigests}}' | jq -e --arg ref "$pinned" 'index($ref) != null' >/dev/null
  "${docker[@]}" run --rm --pull=never --network none "$pinned" python -c \
    "import importlib.util; assert importlib.util.find_spec('$module.main') is not None"
  published[$name]="$uri@$digest"
  printf 'Verified %s by ECR digest: %s\n' "$name" "$digest"
}

publish_and_pull plato-gateway "$1" gateway
publish_and_pull plato-ui "$2" ui

variables=("-var=floci_endpoint=$endpoint" "-var=rehearse_eks=$rehearse_eks")
if [[ $rehearse_eks == true ]]; then
  "${tf[@]}" apply -input=false -auto-approve "${variables[@]}"
  eks=("${aws_env[@]}" aws --endpoint-url "$endpoint" --region us-east-1 eks)
  cluster_endpoint=$("${eks[@]}" describe-cluster --name plato-rehearsal \
    --query 'cluster.endpoint' --output text)
  [[ $cluster_endpoint =~ ^https://(localhost|127\.0\.0\.1):[0-9]+$ ]]
  "${docker[@]}" exec "$node" cat /etc/rancher/k3s/k3s.yaml > "$scratch/kubeconfig"
  env -i PATH="$PATH" HOME="$scratch/home" helm upgrade --install plato-pull-check \
    "$root/../helm/plato-image-smoke" --namespace plato-pull-check --create-namespace \
    --kubeconfig "$scratch/kubeconfig" --kube-apiserver "$cluster_endpoint" \
    --set-string "gatewayImage=${published[plato-gateway]}" \
    --set-string "uiImage=${published[plato-ui]}"
  "${docker[@]}" exec "$node" kubectl wait -n plato-pull-check --for=condition=complete \
    job/plato-pull-check-gateway job/plato-pull-check-ui --timeout=90s
  "${docker[@]}" exec "$node" kubectl get jobs -n plato-pull-check
  if [[ $rehearse_app == true ]]; then
    bash "$root/floci-app-smoke.sh" "$scratch" "$namespace" "$node" \
      "${published[plato-gateway]}" "${published[plato-ui]}"
  fi
fi
"${tf[@]}" plan -input=false -detailed-exitcode "${variables[@]}"
"${tf[@]}" destroy -input=false -auto-approve "${variables[@]}"
