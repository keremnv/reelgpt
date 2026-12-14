#!/usr/bin/env bash
set -euo pipefail
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
cd "${REELGPT_WORK_DIR:-$(dirname "$0")}"
guest_minutes=${REELGPT_GUEST_MINUTES:-225}
fleet_minutes=${REELGPT_FLEET_MINUTES:-235}
[[ $guest_minutes =~ ^[1-9][0-9]*$ && $fleet_minutes =~ ^[1-9][0-9]*$ ]]
(( guest_minutes < fleet_minutes && fleet_minutes <= 235 ))
[[ $(aws sts get-caller-identity --query Account --output text) == "${REELGPT_AWS_ACCOUNT:?set REELGPT_AWS_ACCOUNT}" ]]
[[ $(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value --output text) == 8.0 ]]
[[ $(aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped --query 'length(Reservations[].Instances[])' --output text) == 0 ]]
AZ=${REELGPT_AZ:-us-east-1d}
vpc=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true Name=state,Values=available --query 'Vpcs[0].VpcId' --output text)
instance_type=${REELGPT_L4_TYPE:-g6.xlarge}
case "$instance_type" in
  g6.xlarge) price_cap=0.81 ;;
  g6.2xlarge) price_cap=0.98 ;;
  *) echo "Unsupported L4 worker type" >&2; exit 2 ;;
esac
overrides='[]'
if [[ -n ${REELGPT_FALLBACK_AZS:-} ]]; then
  read -ra zones <<< "$AZ $REELGPT_FALLBACK_AZS"
  for zone in "${zones[@]}"; do
    [[ $zone =~ ^us-east-1[a-f]$ ]]
    candidate=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" Name=default-for-az,Values=true "Name=availability-zone,Values=$zone" Name=map-public-ip-on-launch,Values=true --query 'Subnets[0].SubnetId' --output text)
    [[ $candidate == subnet-* ]]
    [[ $(aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values="$instance_type" "Name=location,Values=$zone" --query 'length(InstanceTypeOfferings)' --output text) == 1 ]]
    overrides=$(jq --arg type "$instance_type" --arg subnet "$candidate" '. + [{InstanceType:$type,SubnetId:$subnet,Priority:length}]' <<< "$overrides")
  done
  subnet=''
else
  subnet=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" Name=default-for-az,Values=true "Name=availability-zone,Values=$AZ" Name=map-public-ip-on-launch,Values=true --query 'Subnets[0].SubnetId' --output text)
  [[ $subnet == subnet-* ]]
  [[ $(aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values="$instance_type" "Name=location,Values=$AZ" --query 'length(InstanceTypeOfferings)' --output text) == 1 ]]
fi
[[ $(aws ec2 describe-images --owners amazon --image-ids ami-0b8f7c7154f9e8f8b --query 'Images[0].[Architecture,State,RootDeviceName]' --output text) == $'x86_64\tavailable\t/dev/xvda' ]]
gateway=$(aws ec2 describe-route-tables --filters "Name=vpc-id,Values=$vpc" Name=association.main,Values=true --query 'RouteTables[0].Routes[?DestinationCidrBlock==`0.0.0.0/0`].GatewayId | [0]' --output text)
[[ $gateway == igw-* ]]
source_ip=$(curl -fsSL --max-time 10 https://checkip.amazonaws.com)
[[ $source_ip =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]
tag="reelgpt-phase2-$(date -u +%y%m%d%H%M%S)"
printf '%s\n' "$tag" > tag
test -s worker-key.pub
aws ec2 import-key-pair --key-name "$tag" --public-key-material fileb://worker-key.pub \
 --tag-specifications "ResourceType=key-pair,Tags=[{Key=Project,Value=ReelGPT},{Key=Run,Value=$tag}]" >/dev/null
sg=$(aws ec2 create-security-group --group-name "$tag" --description 'ReelGPT bounded research worker' --vpc-id "$vpc" \
 --tag-specifications "ResourceType=security-group,Tags=[{Key=Project,Value=ReelGPT},{Key=Run,Value=$tag}]" \
 --query GroupId --output text)
printf '%s\n' "$sg" > group
aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$source_ip/32" >/dev/null
cat > bootstrap <<BOOT
#!/bin/bash
set -eu
systemd-run --unit=reelgpt-guest-deadline --on-active=${guest_minutes}m /usr/sbin/shutdown -h now
systemctl disable --now ecs.service || true
nvidia-ctk runtime configure --runtime=docker
systemctl enable docker
systemctl restart docker
printf 'REELGPT-HOST-ED25519 ' > /dev/console
cat /etc/ssh/ssh_host_ed25519_key.pub > /dev/console
printf 'REELGPT-GPU-BOOTSTRAP-OK\n' > /dev/console
BOOT
jq -n --arg type "$instance_type" --arg ami ami-0b8f7c7154f9e8f8b --arg subnet "$subnet" --arg tag "$tag" --arg sg "$sg" \
 --arg bootstrap "$(base64 -w0 bootstrap)" '{
 ImageId:$ami,InstanceType:$type,KeyName:$tag,UserData:$bootstrap,
 MetadataOptions:{HttpTokens:"required",HttpPutResponseHopLimit:1},
 InstanceInitiatedShutdownBehavior:"terminate",
 BlockDeviceMappings:[{DeviceName:"/dev/xvda",Ebs:{Encrypted:true,DeleteOnTermination:true,VolumeType:"gp3",VolumeSize:60}}],
 TagSpecifications:[("instance","volume") as $kind | {ResourceType:$kind,Tags:[{Key:"Project",Value:"ReelGPT"},{Key:"Run",Value:$tag}]}]
 } + if $subnet != "" then {
   NetworkInterfaces:[{DeviceIndex:0,SubnetId:$subnet,Groups:[$sg],AssociatePublicIpAddress:true,DeleteOnTermination:true}]
 } else {SecurityGroupIds:[$sg]} end' > template.json
lt=$(aws ec2 create-launch-template --launch-template-name "$tag" --launch-template-data file://template.json \
 --tag-specifications "ResourceType=launch-template,Tags=[{Key=Project,Value=ReelGPT},{Key=Run,Value=$tag}]" \
 --query LaunchTemplate.LaunchTemplateId --output text)
printf '%s\n' "$lt" > launch-template
date -u +%Y-%m-%dT%H:%M:%SZ > request-time.txt
deadline=$(date -u -d "+$fleet_minutes minutes" '+%Y-%m-%dT%H:%M:%SZ')
jq -n --arg cap "$price_cap" --arg deadline "$deadline" --arg lt "$lt" --arg tag "$tag" --argjson overrides "$overrides" '{
 Type:"request",ValidUntil:$deadline,TerminateInstancesWithExpiration:true,
 TargetCapacitySpecification:{TotalTargetCapacity:1,OnDemandTargetCapacity:1,SpotTargetCapacity:0,DefaultTargetCapacityType:"on-demand"},
 LaunchTemplateConfigs:[({LaunchTemplateSpecification:{LaunchTemplateId:$lt,Version:"1"}} +
   if ($overrides|length) > 0 then {Overrides:$overrides} else {} end)],
 TagSpecifications:[{ResourceType:"fleet",Tags:[{Key:"Project",Value:"ReelGPT"},{Key:"Run",Value:$tag}]}],
 ClientToken:$tag
 } + if ($overrides|length) > 0 then {OnDemandOptions:{AllocationStrategy:"prioritized",MaxTotalPrice:$cap}} else {} end' > fleet-request.json
set +e
aws ec2 create-fleet --cli-input-json file://fleet-request.json --dry-run > dry-run.log 2>&1
preflight=$?
set -e
if [[ $preflight == 0 ]] || ! grep -q 'DryRunOperation' dry-run.log; then
    sed -E 's/[0-9]{12}/[account]/g' dry-run.log >&2
    exit 1
fi
echo "EC2 Fleet dry run passed. Independent deadlines: ${guest_minutes}m guest shutdown + Fleet ValidUntil $deadline."
aws ec2 create-fleet --cli-input-json file://fleet-request.json --query FleetId --output text > fleet
aws ec2 describe-fleets --fleet-ids "$(cat fleet)" \
 --query 'Fleets[0].[FleetState,Type,TargetCapacitySpecification.TotalTargetCapacity,ValidUntil,TerminateInstancesWithExpiration]' --output text
