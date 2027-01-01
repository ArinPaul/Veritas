#!/usr/bin/env bash
# Run only after testing veritas:azure-v4 locally. Requires an explicit student subscription.
set -euo pipefail
subscription=${1:?Supply the Azure for Students subscription ID}
region=${2:?Supply a region allowed by the student subscription}
[[ "$subscription" =~ ^[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$ ]] || exit 1
account=$(az rest --method get --url "https://management.azure.com/subscriptions/$subscription?api-version=2022-12-01" -o json)
python3 -c 'import json,sys
a=json.load(sys.stdin)
p=a["subscriptionPolicies"]
if a["state"]!="Enabled" or "student" not in p["quotaId"].lower() or p["spendingLimit"]!="On":
    sys.exit("Expected an enabled student subscription with spending limit On")' <<< "$account"
azure() { az "$@" --subscription "$subscription" --only-show-errors; }
image=veritas:azure-v4
[[ "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")" == linux/amd64 ]]
tag=$(docker image inspect --format '{{.Id}}' "$image" | cut -c8-23)
group=veritas-student-rg
registry=veritas$(printf '%s' "$subscription" | shasum -a 256 | cut -c1-14)
if [[ $(azure group exists -n "$group") == true ]]; then
    [[ $(azure group show -n "$group" --query tags.project -o tsv) == veritas-student ]] || exit 1
else
    azure group create -n "$group" -l "$region" --tags project=veritas-student -o none
fi
azure identity create -g "$group" -n veritas-pull -l "$region" -o none
identity=$(azure identity show -g "$group" -n veritas-pull --query id -o tsv)
principal=$(azure identity show -g "$group" -n veritas-pull --query principalId -o tsv)
if ! azure containerapp env show -g "$group" -n veritas-env -o none 2>/dev/null; then
    azure containerapp env create -g "$group" -n veritas-env -l "$region" --logs-destination none -o none
fi
if ! azure acr show -g "$group" -n "$registry" -o none 2>/dev/null; then
    azure acr create -g "$group" -n "$registry" -l "$region" --sku Basic --admin-enabled false --role-assignment-mode rbac -o none
fi
scope=$(azure acr show -g "$group" -n "$registry" --query id -o tsv)
server=$(azure acr show -g "$group" -n "$registry" --query loginServer -o tsv)
azure role assignment create --assignee-object-id "$principal" --assignee-principal-type ServicePrincipal --role AcrPull --scope "$scope" -o none
azure acr login -n "$registry"
remote="$server/veritas:$tag"
docker tag "$image" "$remote"
docker push "$remote"
# 40 replica-hours fit the monthly compute grant at this size if unused elsewhere.
# The subscription budget is an alert, not a spending cap.
capacity=(--cpu 1.25 --memory 2.5Gi --min-replicas 0 --max-replicas 1)
if azure containerapp show -g "$group" -n veritas -o none 2>/dev/null; then
    azure containerapp update -n veritas -g "$group" --image "$remote" "${capacity[@]}" -o none
else
    azure containerapp create -n veritas -g "$group" --environment veritas-env --image "$remote" \
        --user-assigned "$identity" --registry-identity "$identity" --registry-server "$server" \
        "${capacity[@]}" --ingress external --target-port 8000 \
        --allow-insecure false -o none
fi
host=$(azure containerapp show -g "$group" -n veritas --query properties.configuration.ingress.fqdn -o tsv)
echo "https://$host"
curl -fsS --retry 5 --retry-delay 10 --max-time 180 "https://$host/ready"
