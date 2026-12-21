#include <cstdint>
#include <cassert>
#include <cstring>
#include <cstdio>

#include "miner.h"
#include "../core/api/api_model.h"

int opt_n_threads = 1;
volatile int cur_pooln = 0;

struct pool_infos pools[MAX_POOLS] = {};
double stratum_diff = 0.0;
double net_diff = 0.0;



int main(void)
{
	/* Zero-initialized snapshot with name, version, api_version and algo. */
	struct api_summary_snapshot snap = {};
	snap.name = "ccminer";
	snap.version = "2.0.0";
	snap.api_version = APIVERSION;
	std::strcpy(snap.algo, "verthash");
	snap.gpus = 2;
	snap.khs = 1234.56;
	snap.accepted = 100;
	snap.rejected = 2;
	snap.uptime = 3600.0;
	snap.ts = 1234567890u;

	char buf[512];
	memset(buf, 0x5a, sizeof(buf));
	int len = api_format_summary_binary(&snap, buf, sizeof(buf));
	assert(len > 0);
	/* Exact single binary result ending in | and null on nonzero buffer. */
	assert((size_t)len == std::strlen(buf));
	assert(buf[len - 1] == '|');
	assert(buf[len] == '\0');
	assert(std::strstr(buf, "ALGO2") == nullptr);

	/* Length reported with a null pointer and size 0. */
	int full = api_format_summary_binary(&snap, nullptr, 0);
	assert(full == len);

	/* Truncation: full length still reported, no trailing '|' in buffer. */
	char small[8];
	int tlen = api_format_summary_binary(&snap, small, sizeof(small));
	assert(tlen == len);
	assert(std::strchr(small, '|') == nullptr);

	/* No dual object in api_build_summary_json (single mode). */
	json_t *js = api_build_summary_json(&snap);
	assert(js != nullptr);
	assert(json_object_get(js, "dual") == nullptr);
	json_t *hr = json_object_get(js, "hashrate_hs");
	assert(hr != nullptr && json_is_real(hr));
	assert(json_real_value(hr) == snap.khs * 1000.0);
	json_decref(js);

	/* Dual mode snapshot. */
	struct api_summary_snapshot d = snap;
	d.dual = true;
	d.khs2 = 500.0;
	d.accepted2 = 50;
	d.rejected2 = 5;
	d.fused_ratio = 4;
	d.fused_auto = true;
	d.cooling = false;

	char dbuf[1024];
	int dlen = api_format_summary_binary(&d, dbuf, sizeof(dbuf));
	assert(dlen > 0);
	assert((size_t)dlen == std::strlen(dbuf));
	assert(dbuf[dlen - 1] == '|');
	assert(dbuf[dlen] == '\0');
	/* Dual result includes ALGO2=sha3t KHS2 ACC2 REJ2 RATIO FUSED_AUTO COOLING. */
	assert(std::strstr(dbuf, "ALGO2=sha3t") != nullptr);
	assert(std::strstr(dbuf, "KHS2=") != nullptr);
	assert(std::strstr(dbuf, "ACC2=50") != nullptr);
	assert(std::strstr(dbuf, "REJ2=5") != nullptr);
	assert(std::strstr(dbuf, "RATIO=4") != nullptr);
	assert(std::strstr(dbuf, "FUSED_AUTO=1") != nullptr);
	assert(std::strstr(dbuf, "COOLING=0") != nullptr);

	/* Dual JSON hashrate in H/s. */
	json_t *jd = api_build_summary_json(&d);
	assert(jd != nullptr);
	json_t *dual = json_object_get(jd, "dual");
	assert(dual != nullptr);
	json_t *dalgo = json_object_get(dual, "algo");
	assert(dalgo != nullptr && json_is_string(dalgo));
	assert(std::strcmp(json_string_value(dalgo), "sha3t") == 0);
	json_t *dhr = json_object_get(dual, "hashrate_hs");
	assert(dhr != nullptr && json_is_real(dhr));
	assert(json_real_value(dhr) == d.khs2 * 1000.0);
	json_decref(jd);

	return 0;
}
