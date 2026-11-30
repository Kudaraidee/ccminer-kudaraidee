#!/usr/bin/env bash
# HiveOS custom-miner stats for ccminer-kudaraidee.
# Sourced by the HiveOS agent, so this script must define $khs (kH/s) and $stats.

_hive_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z ${MINER_API_PORT:-} ]]; then
	[[ -f "$_hive_dir/h-manifest.conf" ]] && . "$_hive_dir/h-manifest.conf"
fi

_ccminer_field() {
	printf '%s\n' "$1" | tr ';' '\n' | grep -m1 "^$2=" | sed -e 's/.*=//'
}

_ccminer_json_array() {
	(($#)) || { printf '[]'; return; }
	printf '%s\n' "$@" | jq -cs 'map(tonumber? // 0)'
}

# Try the explicit IPv4 loopback first: some HiveOS images resolve localhost
# to ::1 while ccminer binds only 127.0.0.1. Keep localhost as a fallback.
_ccminer_api() {
	local command=$1 host reply
	for host in 127.0.0.1 localhost; do
		reply="$(printf '%s\n' "$command" | nc -w "$api_timeout" "$host" "$MINER_API_PORT" 2>/dev/null | tr -d '\000')"
		[[ -n $reply ]] && { printf '%s' "$reply"; return 0; }
	done
	return 1
}

api_timeout=${API_TIMEOUT:-5}
khs=0
stats='{"hs":[],"khs":[],"hs_units":"khs","total_khs":0,"temp":[],"fan":[],"uptime":0,"ar":[0,0],"bus_numbers":[],"algo":"","ver":""}'

summary="$(_ccminer_api summary)" || summary=''
threads="$(_ccminer_api threads)" || threads=''

if [[ -z $threads && -z $summary ]]; then
	echo -e "${YELLOW-}Failed to read ${CUSTOM_NAME:-ccminer-kudaraidee-linux} stats from ${MINER_API_PORT}${NOCOLOR-}"
	return 0 2>/dev/null || exit 0
fi

uptime="$(_ccminer_field "$summary" UPTIME)"
algo="$(_ccminer_field "$summary" ALGO)"
ac="$(_ccminer_field "$summary" ACC)"
rj="$(_ccminer_field "$summary" REJ)"
ver="$(_ccminer_field "$summary" VER)"
summary_khs="$(_ccminer_field "$summary" KHS)"

[[ $uptime =~ ^[0-9]+$ ]] || uptime=0
[[ $ac =~ ^[0-9]+$ ]] || ac=0
[[ $rj =~ ^[0-9]+$ ]] || rj=0
[[ $summary_khs =~ ^[0-9]+(\.[0-9]+)?$ ]] || summary_khs=0
[[ -n $algo ]] || algo="${CUSTOM_ALGO:-}"
[[ -n $ver ]] || ver="${CUSTOM_VERSION:-}"

striplines="$(printf '%s\n' "$threads" | tr '|' '\n' | tr ';' '\n' | tr -cd '\11\12\15\40-\176')"

mapfile -t cckhs < <(printf '%s\n' "$striplines" | grep -E '^KHS=' | sed -e 's/.*=//')
mapfile -t cctemps < <(printf '%s\n' "$striplines" | grep -E '^TEMP=' | sed -e 's/.*=//')
mapfile -t ccbusids < <(printf '%s\n' "$striplines" | grep -E '^BUS=' | sed -e 's/.*=//')
mapfile -t ccfans < <(printf '%s\n' "$striplines" | grep -E '^FAN=' | sed -e 's/.*=//')

# A zero temperature means this GPU did not come up; do not credit its hashrate.
for i in "${!cckhs[@]}"; do
	[[ ${cctemps[$i]:-} == "0.0" ]] && cckhs[$i]=0
done

khs="$(awk -v values="${cckhs[*]:-}" -v fallback="$summary_khs" 'BEGIN {
	n = split(values, a, " ")
	total = 0
	for (i = 1; i <= n; i++) if (a[i] != "") total += a[i]
	if (total <= 0) total = fallback + 0
	printf "%.3f", total
}')"
[[ $khs =~ ^[0-9]+(\.[0-9]+)?$ ]] || khs=0

hs_json="$(_ccminer_json_array "${cckhs[@]}")"
temp_json="$(_ccminer_json_array "${cctemps[@]}")"
fan_json="$(_ccminer_json_array "${ccfans[@]}")"
bus_json="$(_ccminer_json_array "${ccbusids[@]}")"

stats="$(jq -n \
	--argjson hs "$hs_json" \
	--argjson khs_array "$hs_json" \
	--argjson total_khs "$khs" \
	--argjson temp "$temp_json" \
	--argjson fan "$fan_json" \
	--argjson uptime "$uptime" \
	--argjson ar "[$ac, $rj]" \
	--argjson bus_numbers "$bus_json" \
	--arg algo "$algo" \
	--arg ver "$ver" \
	'{hs: $hs, khs: $khs_array, hs_units: "khs", total_khs: $total_khs,
	  temp: $temp, fan: $fan, uptime: $uptime,
	  ar: $ar, bus_numbers: $bus_numbers, algo: $algo, ver: $ver}')"
