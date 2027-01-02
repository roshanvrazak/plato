#!/usr/bin/env bash
# Called by floci-ecr-rehearsal.sh --app after it creates the disposable cluster.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
scratch=$1
namespace=$2
node=$3
gateway_image=$4
ui_image=$5
[[ $namespace =~ ^plato-ecr-[a-z0-9]+$ && $node == "floci-aws-$namespace-eks-plato-rehearsal" ]]
[[ -s "$scratch/kubeconfig" ]] || exit 2
umask 077

export PLATO_LITELLM_KEY="sk-$(openssl rand -hex 24)"
provision_token=$(openssl rand -hex 24)
passphrase=$(openssl rand -hex 24)
docker=(env -i PATH="$PATH" HOME="$scratch/home" PLATO_LITELLM_KEY="$PLATO_LITELLM_KEY"
  docker --host unix:///var/run/docker.sock --config "$scratch/docker")
container_address() {
  "${docker[@]}" inspect "$1" | jq -er --arg network "$namespace" \
    '.[0].NetworkSettings.Networks[$network].IPAddress | select(length > 0)'
}
# Use the owned bridge route for rollout and retain verification of the
# certificate name issued by Floci. Compose may reprogram published host ports.
endpoint="https://$(container_address "$node"):6443"
kubectl=(env -i PATH="$PATH" HOME="$scratch/home" kubectl --kubeconfig "$scratch/kubeconfig"
  --server "$endpoint" --tls-server-name localhost -n plato-app)
helm=(env -i PATH="$PATH" HOME="$scratch/home" helm --kubeconfig "$scratch/kubeconfig"
  --kube-apiserver "$endpoint" --kube-tls-server-name localhost -n plato-app)
cat > "$scratch/private-network.yaml" <<EOF
networks:
  default:
    external: true
    name: $namespace
EOF
compose=("${docker[@]}" compose -p "$namespace"
  -f "$root/../docker-compose/dev.yaml" -f "$root/../docker-compose/smoke.yaml" -f "$scratch/private-network.yaml")

forward=
cleanup() {
  if [[ -n $forward ]]; then
    kill "$forward" 2>/dev/null || true
    wait "$forward" 2>/dev/null || true
  fi
  "${compose[@]}" down --volumes >/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -n ${PLATO_OLLAMA_CACHE_VOLUME:-} ]]; then
  "${docker[@]}" volume inspect "$PLATO_OLLAMA_CACHE_VOLUME" >/dev/null
  # Copy models only; never let the rehearsal write to the source cache.
  "${compose[@]}" create ollama
  "${docker[@]}" run --rm --network none \
    --mount "type=volume,source=$PLATO_OLLAMA_CACHE_VOLUME,target=/seed,readonly" \
    --mount "type=volume,source=${namespace}_ollama-data,target=/destination" \
    alpine:latest sh -ec 'test -d /seed/models; cp -a /seed/models /destination/'
fi
"${compose[@]}" up -d --wait --wait-timeout 150 postgres redis ollama litellm
if ! "${compose[@]}" exec -T ollama ollama show llama3.2:3b >/dev/null 2>&1; then
  "${compose[@]}" exec -T ollama ollama pull llama3.2:3b
fi

private_address() {
  local id
  id=$("${compose[@]}" ps -q "$1")
  container_address "$id"
}

cat > "$scratch/gateway.env" <<EOF
DATABASE_URL=postgresql://plato:plato@$(private_address postgres):5432/plato
REDIS_URL=redis://$(private_address redis):6379/0
LITELLM_URL=http://$(private_address litellm):4000
LITELLM_API_KEY=$PLATO_LITELLM_KEY
OLLAMA_URL=http://$(private_address ollama):11434
DEMO_PROVISION_TOKEN=$provision_token
EOF
# Check the host API route again after Compose has attached the dependencies.
api_ready=false
for ((attempt=0; attempt<20; attempt++)); do
  if "${kubectl[@]}" --request-timeout=3s get --raw /readyz > "$scratch/api-ready.log" 2>&1; then
    api_ready=true
    break
  fi
  sleep 1
done
if [[ $api_ready != true ]]; then
  cat "$scratch/api-ready.log" >&2
  exit 1
fi
"${kubectl[@]}" create namespace plato-app
"${kubectl[@]}" create secret generic gateway-config --from-env-file="$scratch/gateway.env"
gateway_values=(--set ingress.enabled=false --set-string existingSecret=gateway-config
  --set-string "image.repository=${gateway_image%@*}" --set-string "image.digest=${gateway_image##*@}"
  --set-string image.pullPolicy=Always --set resources.limits.cpu=1 --set resources.limits.memory=384Mi)
"${helm[@]}" upgrade --install plato-gateway "$root/../helm/plato-gateway" "${gateway_values[@]}"
"${kubectl[@]}" rollout status deployment/plato-gateway --timeout=100s

seed_tenant() {
  "${kubectl[@]}" exec deployment/plato-gateway -- python -m gateway.cli "$1" \
    --model local-llama3 --model local-llama3-simulated | awk '/^  plato_/ {print $1}'
}
key_a=$(seed_tenant rehearsal-a)
key_b=$(seed_tenant rehearsal-b)
[[ $key_a == plato_* && $key_b == plato_* && $key_a != "$key_b" ]]
cat > "$scratch/ui.env" <<EOF
DEMO_PASSPHRASE=$passphrase
DEMO_TENANT_A_KEY=$key_a
DEMO_TENANT_B_KEY=$key_b
DEMO_PROVISION_TOKEN=$provision_token
EOF
"${kubectl[@]}" create secret generic ui-config --from-env-file="$scratch/ui.env"
"${helm[@]}" upgrade plato-gateway "$root/../helm/plato-gateway" "${gateway_values[@]}" \
  --set ui.enabled=true --set-string "ui.image=$ui_image" --set-string ui.existingSecret=ui-config
"${kubectl[@]}" rollout status deployment/plato-gateway-ui --timeout=100s

"${kubectl[@]}" port-forward --address 127.0.0.1 service/plato-gateway-ui :8080 > "$scratch/forward.log" 2>&1 &
forward=$!
for ((attempt=0; attempt<80; attempt++)); do
  url=$(sed -n 's/^Forwarding from \(127\.0\.0\.1:[0-9]*\) -> 8080$/http:\/\/\1/p' "$scratch/forward.log")
  [[ -z $url ]] || break
  kill -0 "$forward"
  sleep .25
done
if [[ -z $url ]]; then
  cat "$scratch/forward.log" >&2
  exit 1
fi
PLATO_SMOKE_URL="$url" PLATO_SMOKE_PASSPHRASE="$passphrase" python "$root/floci-browser-smoke.py"
