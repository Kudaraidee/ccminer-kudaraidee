/*
 * Copyright 2010 Jeff Garzik
 * Copyright 2012-2014 pooler
 * Copyright 2014 ccminer team
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the Free
 * Software Foundation; either version 2 of the License, or (at your option)
 * any later version.  See COPYING for more details.
 */

//#define _GNU_SOURCE
#include <ccminer-config.h>
#include <atomic>

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
#include <unistd.h>
#include <jansson.h>
#include <curl/curl.h>
#include <openssl/bn.h>
#include <sys/stat.h>
#include <time.h>
#ifdef WIN32
#include "compat/winansi.h"
#include <winsock2.h>
#include <mstcpip.h>
#else
#include <errno.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#endif
#include "miner.h"
#include "algos.h"
#include "compat/elist.h"

#include "algos/cryptonight/xmr-rpc.h"
#include "algos/nebhash/nebhash.h"

extern pthread_mutex_t stratum_sock_lock;
extern pthread_mutex_t stratum_work_lock;
extern bool opt_debug_diff;

bool opt_tracegpu = false;

struct data_buffer {
	void		*buf;
	size_t		len;
};

struct upload_buffer {
	const void	*buf;
	size_t		len;
	size_t		pos;
};

struct header_info {
	char		*lp_path;
	char		*reason;
	char		*stratum_url;
};

struct tq_ent {
	void			*data;
	struct list_head	q_node;
};

struct thread_q {
	struct list_head	q;

	bool frozen;

	pthread_mutex_t		mutex;
	pthread_cond_t		cond;
};

void applog(int prio, const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);

#ifdef HAVE_SYSLOG_H
	if (use_syslog) {
		va_list ap2;
		char *buf;
		int len;

		/* custom colors to syslog prio */
		if (prio > LOG_DEBUG) {
			switch (prio) {
				case LOG_BLUE: prio = LOG_NOTICE; break;
			}
		}

		va_copy(ap2, ap);
		len = vsnprintf(NULL, 0, fmt, ap2) + 1;
		va_end(ap2);
		buf = (char*) alloca(len);
		if (vsnprintf(buf, len, fmt, ap) >= 0)
			syslog(prio, "%s", buf);
	}
#else
	if (0) {}
#endif
	else {
		const char* color = "";
		const time_t now = time(NULL);
		char *f;
		int len;
		struct tm tm;

		localtime_r(&now, &tm);

		switch (prio) {
			case LOG_ERR:     color = CL_RED; break;
			case LOG_WARNING: color = CL_YLW; break;
			case LOG_NOTICE:  color = CL_WHT; break;
			case LOG_INFO:    color = ""; break;
			case LOG_DEBUG:   color = CL_GRY; break;

			case LOG_BLUE:
				prio = LOG_NOTICE;
				color = CL_CYN;
				break;
		}
		if (!use_colors)
			color = "";

		len = 40 + (int) strlen(fmt) + 2;
		f = (char*) alloca(len);
		sprintf(f, "[%d-%02d-%02d %02d:%02d:%02d]%s %s%s\n",
			tm.tm_year + 1900,
			tm.tm_mon + 1,
			tm.tm_mday,
			tm.tm_hour,
			tm.tm_min,
			tm.tm_sec,
			color,
			fmt,
			use_colors ? CL_N : ""
		);
		if (prio == LOG_RAW) {
			// no time prefix, for ccminer -n
			sprintf(f, "%s%s\n", fmt, CL_N);
		}
		pthread_mutex_lock(&applog_lock);
		vfprintf(stdout, f, ap);	/* atomic write to stdout */
		fflush(stdout);
		pthread_mutex_unlock(&applog_lock);
	}
	va_end(ap);
}

extern int gpu_threads;
// Use different prefix if multiple cpu threads per gpu
// Also, auto hide LOG_DEBUG if --debug (-D) is not used
void gpulog(int prio, int thr_id, const char *fmt, ...)
{
	char _ALIGN(128) pfmt[128];
	char _ALIGN(128) line[256];
	int len, dev_id = device_map[thr_id % MAX_GPUS];
	va_list ap;

	if (prio == LOG_DEBUG && !opt_debug)
		return;

	if (gpu_threads > 1)
		len = snprintf(pfmt, 128, "GPU T%d: %s", thr_id, fmt);
	else
		len = snprintf(pfmt, 128, "GPU #%d: %s", dev_id, fmt);
	pfmt[sizeof(pfmt)-1]='\0';

	va_start(ap, fmt);

	if (len && vsnprintf(line, sizeof(line), pfmt, ap)) {
		line[sizeof(line)-1]='\0';
		applog(prio, "%s", line);
	} else {
		fprintf(stderr, "%s OOM!\n", __func__);
	}

	va_end(ap);
}

/* Get default config.json path (system specific) */
void get_defconfig_path(char *out, size_t bufsize, char *argv0)
{
	char *cmd = strdup(argv0);
	char *dir = dirname(cmd);
	const char *sep = strstr(dir, "\\") ? "\\" : "/";
	struct stat info;
#ifdef WIN32
	snprintf(out, bufsize, "%s\\ccminer\\ccminer.conf\0", getenv("APPDATA"));
#else
	snprintf(out, bufsize, "%s\\.ccminer\\ccminer.conf", getenv("HOME"));
#endif
	if (dir && stat(out, &info) != 0) {
		// binary folder if not present in user folder
		snprintf(out, bufsize, "%s%sccminer.conf%s", dir, sep, "");
	}
	if (stat(out, &info) != 0) {
		out[0] = '\0';
		return;
	}
	out[bufsize - 1] = '\0';
	free(cmd);
#ifdef WIN32
	if (dir) free(dir);
#endif
}

void format_hashrate_unit(double hashrate, char *output, const char *unit)
{
	char prefix[2] = { 0, 0 };

	if (hashrate < 10000) {
		// nop
	}
	else if (hashrate < 1e7) {
		prefix[0] = 'k';
		hashrate *= 1e-3;
	}
	else if (hashrate < 1e10) {
		prefix[0] = 'M';
		hashrate *= 1e-6;
	}
	else if (hashrate < 1e13) {
		prefix[0] = 'G';
		hashrate *= 1e-9;
	}
	else {
		prefix[0] = 'T';
		hashrate *= 1e-12;
	}

	sprintf(output, "%.2f %s%s", hashrate, prefix, unit);
}

/* Difficulty for display: 3 decimals from 1 up, 6 below 1, and below 0.001
 * enough for 3 significant digits (no exponent). At most 21 chars, so
 * FORMAT_DIFF_LEN always holds it; past 1e20 it falls back to "%g". */
const char* format_diff(double diff, char *output, size_t len)
{
	const double a = fabs(diff);
	int prec = 3;
	if (!(a < 1e20)) {  /* also inf and nan */
		snprintf(output, len, "%g", diff);
		return output;
	}
	if (a >= 1e12)
		prec = 0;
	else if (a > 0. && a < 1.) {
		prec = 6;
		if (a < 1e-3) {
			prec = 2 - (int) floor(log10(a));
			if (prec > 12) prec = 12;
		}
	}
	snprintf(output, len, "%.*f", prec, diff);
	return output;
}

static void databuf_free(struct data_buffer *db)
{
	if (!db)
		return;

	free(db->buf);

	memset(db, 0, sizeof(*db));
}

static size_t all_data_cb(const void *ptr, size_t size, size_t nmemb,
			  void *user_data)
{
	struct data_buffer *db = (struct data_buffer *)user_data;
	size_t len = size * nmemb;
	size_t oldlen, newlen;
	void *newmem;
	static const uchar zero = 0;

	oldlen = db->len;
	newlen = oldlen + len;

	newmem = realloc(db->buf, newlen + 1);
	if (!newmem)
		return 0;

	db->buf = newmem;
	db->len = newlen;
	memcpy((char*)db->buf + oldlen, ptr, len);
	memcpy((char*)db->buf + newlen, &zero, 1);	/* null terminate */

	return len;
}

static size_t upload_data_cb(void *ptr, size_t size, size_t nmemb,
			     void *user_data)
{
	struct upload_buffer *ub = (struct upload_buffer *)user_data;
	unsigned int len = (unsigned int)(size * nmemb);

	if (len > ub->len - ub->pos)
		len = (unsigned int)(ub->len - ub->pos);

	if (len) {
		memcpy(ptr, (char*)ub->buf + ub->pos, len);
		ub->pos += len;
	}

	return len;
}

#if LIBCURL_VERSION_NUM >= 0x071200
static int seek_data_cb(void *user_data, curl_off_t offset, int origin)
{
	struct upload_buffer *ub = (struct upload_buffer *)user_data;
	
	switch (origin) {
	case SEEK_SET:
		ub->pos = (size_t)offset;
		break;
	case SEEK_CUR:
		ub->pos += (size_t)offset;
		break;
	case SEEK_END:
		ub->pos = ub->len + (size_t)offset;
		break;
	default:
		return 1; /* CURL_SEEKFUNC_FAIL */
	}

	return 0; /* CURL_SEEKFUNC_OK */
}
#endif

static size_t resp_hdr_cb(void *ptr, size_t size, size_t nmemb, void *user_data)
{
	struct header_info *hi = (struct header_info *)user_data;
	size_t remlen, slen, ptrlen = size * nmemb;
	char *rem, *val = NULL, *key = NULL;
	void *tmp;

	val = (char*)calloc(1, ptrlen);
	key = (char*)calloc(1, ptrlen);
	if (!key || !val)
		goto out;

	tmp = memchr(ptr, ':', ptrlen);
	if (!tmp || (tmp == ptr))	/* skip empty keys / blanks */
		goto out;
	slen = (size_t)((char*)tmp - (char*)ptr);
	if ((slen + 1) == ptrlen)	/* skip key w/ no value */
		goto out;
	memcpy(key, ptr, slen);		/* store & nul term key */
	key[slen] = 0;

	rem = (char*)ptr + slen + 1;		/* trim value's leading whitespace */
	remlen = ptrlen - slen - 1;
	while ((remlen > 0) && (isspace(*rem))) {
		remlen--;
		rem++;
	}

	memcpy(val, rem, remlen);	/* store value, trim trailing ws */
	val[remlen] = 0;
	while ((*val) && (isspace(val[strlen(val) - 1]))) {
		val[strlen(val) - 1] = 0;
	}
	if (!*val)			/* skip blank value */
		goto out;

	if (!strcasecmp("X-Long-Polling", key)) {
		hi->lp_path = val;	/* X-Mining-Extensions: longpoll */
		val = NULL;
	}

	if (!strcasecmp("X-Reject-Reason", key)) {
		hi->reason = val;	/* X-Mining-Extensions: reject-reason */
		//applog(LOG_WARNING, "%s:%s", key, val);
		val = NULL;
	}

	if (!strcasecmp("X-Stratum", key)) {
		hi->stratum_url = val;	/* steal memory reference */
		val = NULL;
	}

	if (!strcasecmp("X-Nonce-Range", key)) {
		/* todo when available: X-Mining-Extensions: noncerange */
	}
out:
	free(key);
	free(val);
	return ptrlen;
}

#if LIBCURL_VERSION_NUM >= 0x070f06
static int sockopt_keepalive_cb(void *userdata, curl_socket_t fd,
	curlsocktype purpose)
{
	int keepalive = 1;
	int tcp_keepcnt = 3;
	int tcp_keepidle = 50;
	int tcp_keepintvl = 50;
#ifdef WIN32
	DWORD outputBytes;
#endif

#ifndef WIN32	
	if (unlikely(setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &keepalive,
		sizeof(keepalive))))
		return 1;
#ifdef __linux
	if (unlikely(setsockopt(fd, SOL_TCP, TCP_KEEPCNT,
		&tcp_keepcnt, sizeof(tcp_keepcnt))))
		return 1;
	if (unlikely(setsockopt(fd, SOL_TCP, TCP_KEEPIDLE,
		&tcp_keepidle, sizeof(tcp_keepidle))))
		return 1;
	if (unlikely(setsockopt(fd, SOL_TCP, TCP_KEEPINTVL,
		&tcp_keepintvl, sizeof(tcp_keepintvl))))
		return 1;
#endif /* __linux */
#ifdef __APPLE_CC__
	if (unlikely(setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE,
		&tcp_keepintvl, sizeof(tcp_keepintvl))))
		return 1;
#endif /* __APPLE_CC__ */
#else /* WIN32 */
	struct tcp_keepalive vals;
	vals.onoff = 1;
	vals.keepalivetime = tcp_keepidle * 1000;
	vals.keepaliveinterval = tcp_keepintvl * 1000;	
	if (unlikely(WSAIoctl(fd, SIO_KEEPALIVE_VALS, &vals, sizeof(vals),
		NULL, 0, &outputBytes, NULL, NULL)))
		return 1;
#endif /* WIN32 */

	return 0;
}
#endif

/* For getwork (longpoll or wallet) - not stratum pools!
 * DO NOT USE DIRECTLY
 */
static void configure_pool_tls(CURL *curl, bool http_rpc)
{
	if (opt_no_strict_ssl) {
		curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
		curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);
	} else if (opt_cert) {
		curl_easy_setopt(curl, CURLOPT_CAINFO, opt_cert);
		// Preserve HTTP RPC's support for trusted certificates used across hostnames.
		if (http_rpc)
			curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);
	}
}

static json_t *json_rpc_call(CURL *curl, const char *url,
		      const char *userpass, const char *rpc_req,
		      bool longpoll_scan, bool longpoll, bool keepalive, int *curl_err)
{
	json_t *val, *err_val, *res_val;
	int rc;
	struct data_buffer all_data = { 0 };
	struct upload_buffer upload_data;
	json_error_t err;
	struct curl_slist *headers = NULL;
	char *httpdata;
	char len_hdr[64], hashrate_hdr[64];
	char curl_err_str[CURL_ERROR_SIZE] = { 0 };
	long timeout = longpoll ? opt_timeout : opt_timeout/2;
	struct header_info hi = { 0 };
	bool lp_scanning = longpoll_scan && !have_longpoll;

	/* it is assumed that 'curl' is freshly [re]initialized at this pt */

	if (opt_protocol)
		curl_easy_setopt(curl, CURLOPT_VERBOSE, 1);
	curl_easy_setopt(curl, CURLOPT_URL, url);
	configure_pool_tls(curl, true);
	curl_easy_setopt(curl, CURLOPT_ENCODING, "");
	curl_easy_setopt(curl, CURLOPT_FAILONERROR, 0);
	curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1);
	curl_easy_setopt(curl, CURLOPT_TCP_NODELAY, 1);
	curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, all_data_cb);
	curl_easy_setopt(curl, CURLOPT_WRITEDATA, &all_data);
	curl_easy_setopt(curl, CURLOPT_READFUNCTION, upload_data_cb);
	curl_easy_setopt(curl, CURLOPT_READDATA, &upload_data);
#if LIBCURL_VERSION_NUM >= 0x071200
	curl_easy_setopt(curl, CURLOPT_SEEKFUNCTION, &seek_data_cb);
	curl_easy_setopt(curl, CURLOPT_SEEKDATA, &upload_data);
#endif
	curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curl_err_str);
	curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1);
	curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout);
	curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, resp_hdr_cb);
	curl_easy_setopt(curl, CURLOPT_HEADERDATA, &hi);
	if (opt_proxy) {
		curl_easy_setopt(curl, CURLOPT_PROXY, opt_proxy);
		curl_easy_setopt(curl, CURLOPT_PROXYTYPE, opt_proxy_type);
	}
	if (userpass) {
		curl_easy_setopt(curl, CURLOPT_USERPWD, userpass);
		curl_easy_setopt(curl, CURLOPT_HTTPAUTH, CURLAUTH_BASIC);
	}
#if LIBCURL_VERSION_NUM >= 0x070f06
	if (keepalive)
		curl_easy_setopt(curl, CURLOPT_SOCKOPTFUNCTION, sockopt_keepalive_cb);
#endif
	curl_easy_setopt(curl, CURLOPT_POST, 1);

	if (opt_protocol)
		applog(LOG_DEBUG, "JSON protocol request:\n%s", rpc_req);

	upload_data.buf = rpc_req;
	upload_data.len = strlen(rpc_req);
	upload_data.pos = 0;
	sprintf(len_hdr, "Content-Length: %lu", (unsigned long) upload_data.len);
	sprintf(hashrate_hdr, "X-Mining-Hashrate: %llu", (unsigned long long) global_hashrate);

	char ua_hdr[256];
	snprintf(ua_hdr, sizeof(ua_hdr), "User-Agent: %s", opt_user_agent ? opt_user_agent : USER_AGENT);

	headers = curl_slist_append(headers, "Content-Type: application/json");
	headers = curl_slist_append(headers, len_hdr);
	headers = curl_slist_append(headers, ua_hdr);
	headers = curl_slist_append(headers, "X-Mining-Extensions: longpoll noncerange reject-reason");
	headers = curl_slist_append(headers, hashrate_hdr);
	headers = curl_slist_append(headers, "Accept:"); /* disable Accept hdr*/
	headers = curl_slist_append(headers, "Expect:"); /* disable Expect hdr*/

	curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

	rc = curl_easy_perform(curl);
	if (curl_err != NULL)
		*curl_err = rc;
	if (rc) {
		if (!(longpoll && rc == CURLE_OPERATION_TIMEDOUT)) {
			applog(LOG_ERR, "HTTP request failed: %s", curl_err_str);
			goto err_out;
		}
	}

	/* If X-Stratum was found, activate Stratum */
	if (want_stratum && hi.stratum_url &&
	    (!strncasecmp(hi.stratum_url, "stratum+tcp://", 14) ||
	     !strncasecmp(hi.stratum_url, "stratum+ssl://", 14) ||
	     !strncasecmp(hi.stratum_url, "stratum+tcps://", 15) ||
	     !strncasecmp(hi.stratum_url, "stratum+neb://", 14) ||
	     !strncasecmp(hi.stratum_url, "stratum+nebs://", 15)) &&
	    !(opt_proxy && opt_proxy_type == CURLPROXY_HTTP)) {
		have_stratum = true;
		tq_push(thr_info[stratum_thr_id].q, hi.stratum_url);
		hi.stratum_url = NULL;
	}

	/* If X-Long-Polling was found, activate long polling */
	if (lp_scanning && hi.lp_path && !have_stratum) {
		have_longpoll = true;
		tq_push(thr_info[longpoll_thr_id].q, hi.lp_path);
		hi.lp_path = NULL;
	}

	if (!all_data.buf || !all_data.len) {
		if (!have_longpoll) // seems normal on longpoll timeout
			applog(LOG_ERR, "Empty data received in json_rpc_call.");
		goto err_out;
	}

	httpdata = (char*) all_data.buf;

	if (*httpdata != '{' && *httpdata != '[') {
		long errcode = 0;
		CURLcode c = curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &errcode);
		if (c == CURLE_OK && errcode == 401) {
			applog(LOG_ERR, "You are not authorized, check your login and password.");
			goto err_out;
		}
	}

	val = JSON_LOADS(httpdata, &err);
	if (!val) {
		applog(LOG_ERR, "JSON decode failed(%d): %s", err.line, err.text);
		if (opt_protocol)
			applog(LOG_DEBUG, "%s", httpdata);
		goto err_out;
	}

	if (opt_protocol) {
		char *s = json_dumps(val, JSON_INDENT(3));
		applog(LOG_DEBUG, "JSON protocol response:\n%s\n", s);
		free(s);
	}

	/* JSON-RPC valid response returns a non-null 'result',
	 * and a null 'error'. */
	res_val = json_object_get(val, "result");
	err_val = json_object_get(val, "error");

	if (!res_val || json_is_null(res_val) ||
	    (err_val && !json_is_null(err_val))) {
		char *s = NULL;

		if (err_val) {
			s = json_dumps(err_val, 0);
			json_t *msg = json_object_get(err_val, "message");
			json_t *err_code = json_object_get(err_val, "code");
			if (curl_err && json_integer_value(err_code))
				*curl_err = (int) json_integer_value(err_code);

			if (json_is_string(msg)) {
				free(s);
				s = strdup(json_string_value(msg));
				if (have_longpoll && s && !strcmp(s, "method not getwork")) {
					json_decref(err_val);
					free(s);
					goto err_out;
				}
			}
			json_decref(err_val);
		}
		else
			s = strdup("(unknown reason)");

		if (!curl_err || opt_debug)
			applog(LOG_ERR, "JSON-RPC call failed: %s", s);

		free(s);

		goto err_out;
	}

	if (hi.reason)
		json_object_set_new(val, "reject-reason", json_string(hi.reason));

	databuf_free(&all_data);
	curl_slist_free_all(headers);
	curl_easy_reset(curl);
	return val;

err_out:
	free(hi.lp_path);
	free(hi.reason);
	free(hi.stratum_url);
	databuf_free(&all_data);
	curl_slist_free_all(headers);
	curl_easy_reset(curl);
	return NULL;
}

/* getwork calls with pool pointer (wallet/longpoll pools) */
json_t *json_rpc_call_pool(CURL *curl, struct pool_infos *pool, const char *req,
	bool longpoll_scan, bool longpoll, int *curl_err)
{
	char userpass[512];
	// todo, malloc and store that in pool array
	snprintf(userpass, sizeof(userpass), "%s%c%s", pool->user,
		strlen(pool->pass)?':':'\0', pool->pass);

	return json_rpc_call(curl, pool->url, userpass, req, longpoll_scan, false, false, curl_err);
}

/* called only from longpoll thread, we have the lp_url */
json_t *json_rpc_longpoll(CURL *curl, char *lp_url, struct pool_infos *pool, const char *req, int *curl_err)
{
	char userpass[512];
	snprintf(userpass, sizeof(userpass), "%s%c%s", pool->user,
		strlen(pool->pass)?':':'\0', pool->pass);

	// on pool rotate by time-limit, this keepalive can be a problem
	bool keepalive = pool->time_limit == 0 || pool->time_limit > opt_timeout;

	return json_rpc_call(curl, lp_url, userpass, req, false, true, keepalive, curl_err);
}

json_t *json_load_url(char* cfg_url, json_error_t *err)
{
	char err_str[CURL_ERROR_SIZE] = { 0 };
	struct data_buffer all_data = { 0 };
	int rc = 0; json_t *cfg = NULL;
	CURL *curl = curl_easy_init();
	if (unlikely(!curl)) {
		applog(LOG_ERR, "Remote config init failed!");
		return NULL;
	}
	curl_easy_setopt(curl, CURLOPT_URL, cfg_url);
	curl_easy_setopt(curl, CURLOPT_FRESH_CONNECT, 1);
	curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15);
	curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, err_str);
	curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1);
	curl_easy_setopt(curl, CURLOPT_TCP_NODELAY, 1);
	curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, all_data_cb);
	curl_easy_setopt(curl, CURLOPT_WRITEDATA, &all_data);
	if (opt_proxy) {
		curl_easy_setopt(curl, CURLOPT_PROXY, opt_proxy);
		curl_easy_setopt(curl, CURLOPT_PROXYTYPE, opt_proxy_type);
	} else if (getenv("http_proxy")) {
		if (getenv("all_proxy"))
			curl_easy_setopt(curl, CURLOPT_PROXY, getenv("all_proxy"));
		else if (getenv("ALL_PROXY"))
			curl_easy_setopt(curl, CURLOPT_PROXY, getenv("ALL_PROXY"));
		else
			curl_easy_setopt(curl, CURLOPT_PROXY, "");
	}
	rc = curl_easy_perform(curl);
	if (rc) {
		applog(LOG_ERR, "Remote config read failed: %s", err_str);
		goto err_out;
	}
	if (!all_data.buf || !all_data.len) {
		applog(LOG_ERR, "Empty data received for config");
		goto err_out;
	}

	cfg = JSON_LOADS((char*)all_data.buf, err);
err_out:
	curl_easy_cleanup(curl);
	return cfg;
}

/**
 * Unlike malloc, calloc set the memory to zero
 */
void *aligned_calloc(int size)
{
	const int ALIGN = 64; // cache line
#ifdef _MSC_VER
	void* res = _aligned_malloc(size, ALIGN);
	memset(res, 0, size);
	return res;
#else
	void *mem = calloc(1, size+ALIGN+sizeof(uintptr_t));
	void **ptr = (void**)((size_t)(((uintptr_t)(mem))+ALIGN+sizeof(uintptr_t)) & ~(ALIGN-1));
	ptr[-1] = mem;
	return ptr;
#endif
}

void aligned_free(void *ptr)
{
#ifdef _MSC_VER
	_aligned_free(ptr);
#else
	free(((void**)ptr)[-1]);
#endif
}

void cbin2hex(char *out, const char *in, size_t len)
{
	if (out) {
		unsigned int i;
		for (i = 0; i < len; i++)
			sprintf(out + (i * 2), "%02x", (uint8_t)in[i]);
	}
}

char *bin2hex(const uchar *in, size_t len)
{
	char *s = (char*)malloc((len * 2) + 1);
	if (!s)
		return NULL;

	cbin2hex(s, (const char *) in, len);

	return s;
}

bool hex2bin(void *output, const char *hexstr, size_t len)
{
	uchar *p = (uchar *) output;
	char hex_byte[4];
	char *ep;

	hex_byte[2] = '\0';

	while (*hexstr && len) {
		if (!hexstr[1]) {
			applog(LOG_ERR, "hex2bin str truncated");
			return false;
		}
		hex_byte[0] = hexstr[0];
		hex_byte[1] = hexstr[1];
		*p = (uchar) strtol(hex_byte, &ep, 16);
		if (*ep) {
			applog(LOG_ERR, "hex2bin failed on '%s'", hex_byte);
			return false;
		}
		p++;
		hexstr += 2;
		len--;
	}

	return (len == 0 && *hexstr == 0) ? true : false;
}

/* Subtract the `struct timeval' values X and Y,
   storing the result in RESULT.
   Return 1 if the difference is negative, otherwise 0.  */
int timeval_subtract(struct timeval *result, struct timeval *x,
	struct timeval *y)
{
	/* Perform the carry for the later subtraction by updating Y. */
	if (x->tv_usec < y->tv_usec) {
		int nsec = (y->tv_usec - x->tv_usec) / 1000000 + 1;
		y->tv_usec -= 1000000 * nsec;
		y->tv_sec += nsec;
	}
	if (x->tv_usec - y->tv_usec > 1000000) {
		int nsec = (x->tv_usec - y->tv_usec) / 1000000;
		y->tv_usec += 1000000 * nsec;
		y->tv_sec -= nsec;
	}

	/* Compute the time remaining to wait.
	 * `tv_usec' is certainly positive. */
	result->tv_sec = x->tv_sec - y->tv_sec;
	result->tv_usec = x->tv_usec - y->tv_usec;

	/* Return 1 if result is negative. */
	return x->tv_sec < y->tv_sec;
}

bool fulltest(const uint32_t *hash, const uint32_t *target)
{
	int i;
	bool rc = true;
	
	for (i = 7; i >= 0; i--) {
		if (hash[i] > target[i]) {
			rc = false;
			break;
		}
		if (hash[i] < target[i]) {
			rc = true;
			break;
		}
		if (hash[1] == target[1]) {
			applog(LOG_NOTICE, "We found a close match!");
		}
	}

	if ((!rc && opt_debug) || opt_debug_diff) {
		uint32_t hash_be[8], target_be[8];
		char *hash_str, *target_str;
		
		for (i = 0; i < 8; i++) {
			be32enc(hash_be + i, hash[7 - i]);
			be32enc(target_be + i, target[7 - i]);
		}
		hash_str = bin2hex((uchar *)hash_be, 32);
		target_str = bin2hex((uchar *)target_be, 32);

		applog(LOG_DEBUG, "DEBUG: %s\nHash:   %s\nTarget: %s",
			rc ? "hash <= target"
			   : CL_YLW "hash > target (false positive)" CL_N,
			hash_str,
			target_str);

		free(hash_str);
		free(target_str);
	}

	return rc;
}

/* second GPU nonce, already hashed by the caller: count it only if it passes the full target */
bool work_check_second_nonce(int thr_id, struct work *work, uint32_t *vhash)
{
	if (vhash[7] <= work->target[7] && fulltest(vhash, work->target)) {
		bn_set_target_ratio(work, vhash, 1);
		work->valid_nonces++;
		return true;
	}
	gpu_increment_reject(thr_id);
	if (!opt_quiet)
		gpulog(LOG_WARNING, thr_id, "result for %08x does not validate on CPU!", work->nonces[1]);
	return false;
}

// Only used by stratum pools
void diff_to_target(uint32_t *target, double diff)
{
	uint64_t m;
	int k;

	for (k = 6; k > 0 && diff > 1.0; k--)
		diff /= 4294967296.0;
	m = (uint64_t)(4294901760.0 / diff);
	if (m == 0 && k == 6)
		memset(target, 0xff, 32);
	else {
		memset(target, 0, 32);
		target[k] = (uint32_t)m;
		target[k + 1] = (uint32_t)(m >> 32);
	}
}

// Only used by stratum pools
void work_set_target(struct work* work, double diff)
{
	diff_to_target(work->target, diff);
	work->targetdiff = diff;
}


// Only used by longpoll pools
double target_to_diff(uint32_t* target)
{
	uchar* tgt = (uchar*) target;
	uint64_t m =
		(uint64_t)tgt[29] << 56 |
		(uint64_t)tgt[28] << 48 |
		(uint64_t)tgt[27] << 40 |
		(uint64_t)tgt[26] << 32 |
		(uint64_t)tgt[25] << 24 |
		(uint64_t)tgt[24] << 16 |
		(uint64_t)tgt[23] << 8  |
		(uint64_t)tgt[22] << 0;

	if (!m)
		return 0.;
	else
		return (double)0x0000ffff00000000/m;
}

// Difficulty of a 256-bit share target delivered MSB-first, as KawPoW-family
// pools do via mining.set_target (instead of a numeric mining.set_difficulty).
double kawpow_target_to_diff(const unsigned char* target_be)
{
	uint32_t t[8];
	for (int i = 0; i < 8; i++)
		t[7 - i] = be32dec(target_be + 4 * i);
	return target_to_diff(t);
}

// XHash / EthereumStratum pools express difficulty in units of 2^32 hashes.
// The share boundary is floor((2^256 - 1) / (diff * 2^32)), stored MSB-first.
static void xhash_diff_to_target(unsigned char target_be[32], double diff)
{
	BN_CTX *ctx = BN_CTX_new();
	BIGNUM *max = BN_new(), *hashes = BN_new(), *result = BN_new();

	BN_one(max);
	BN_lshift(max, max, 256);
	BN_sub_word(max, 1);

	/* floor(diff * 2^32), computed in two 32-bit halves for portability. */
	uint64_t h = (uint64_t)(diff * 4294967296.0);
	if (h == 0) h = 1;
	BN_set_word(hashes, (BN_ULONG)(h >> 32));
	BN_lshift(hashes, hashes, 32);
	BN_add_word(hashes, (BN_ULONG)(h & 0xffffffffu));

	BN_div(result, NULL, max, hashes, ctx);

	memset(target_be, 0, 32);
	int n = BN_num_bytes(result);
	if (n > 32) n = 32;
	BN_bn2bin(result, target_be + (32 - n));

	BN_free(max); BN_free(hashes); BN_free(result);
	BN_CTX_free(ctx);
}

#ifdef WIN32
#define socket_blocks() (WSAGetLastError() == WSAEWOULDBLOCK)
#else
#define socket_blocks() (errno == EAGAIN || errno == EWOULDBLOCK)
#endif

static bool send_bytes(struct stratum_ctx *sctx, const char *s, ssize_t len)
{
	ssize_t sent = 0;
	if (!sctx->curl) return false;

	while (len > 0) {
		struct timeval timeout = {0, 0};
		ssize_t n;
		fd_set wd;

		FD_ZERO(&wd);
		FD_SET(sctx->sock, &wd);
		if (select((int)sctx->sock + 1, NULL, &wd, NULL, &timeout) < 1)
			return false;
#if LIBCURL_VERSION_NUM >= 0x071202
		{
			size_t nsent = 0;
			CURLcode rc = curl_easy_send(sctx->curl, s + sent, (size_t)len, &nsent);
			if (rc != CURLE_OK) {
				if (rc != CURLE_AGAIN)
					return false;
				n = 0;
			} else
				n = (ssize_t)nsent;
		}
#else
		n = send(sctx->sock, s + sent, len, 0);
		if (n < 0) {
			if (!socket_blocks())
				return false;
			n = 0;
		}
#endif
		sent += n;
		len -= n;
	}

	return true;
}

/* caller holds stratum_sock_lock; s must have room for the '\n' */
static bool send_line(struct stratum_ctx *sctx, char *s)
{
	ssize_t len = (ssize_t)strlen(s);
	s[len++] = '\n';
	return send_bytes(sctx, s, len);
}

/* NEB native work protocol (stratum+neb:// / stratum+nebs://), defined below */
static std::atomic<bool> nebw_on{false};
static char *nebw_recv_line(struct stratum_ctx *sctx);
static bool nebw_have_frame(void);
static ssize_t nebw_fill(struct stratum_ctx *sctx);

bool stratum_send_line(struct stratum_ctx *sctx, char *s)
{
	bool ret = false;

	/* a native NEB session speaks binary frames only; a JSON line would
	 * make the pool close the session */
	if (nebw_on) {
		if (opt_debug)
			applog(LOG_DEBUG, "NEB work protocol: not sent: %s", s);
		return true;
	}

	if (opt_protocol)
		applog(LOG_DEBUG, "> %s", s);

	pthread_mutex_lock(&stratum_sock_lock);
	ret = send_line(sctx, s);
	pthread_mutex_unlock(&stratum_sock_lock);

	return ret;
}

static bool socket_full(curl_socket_t sock, int timeout)
{
	struct timeval tv;
	fd_set rd;

	FD_ZERO(&rd);
	FD_SET(sock, &rd);
	tv.tv_sec = timeout;
	tv.tv_usec = 0;
	if (select((int)sock + 1, &rd, NULL, NULL, &tv) > 0)
		return true;
	return false;
}

bool stratum_socket_full(struct stratum_ctx *sctx, int timeout)
{
	if (!sctx->sockbuf) return false;
	if (nebw_on)
		return nebw_have_frame() || nebw_fill(sctx) != 0 || socket_full(sctx->sock, timeout);
	return strlen(sctx->sockbuf) || socket_full(sctx->sock, timeout);
}

#define RBUFSIZE 2048
#define RECVSIZE (RBUFSIZE - 4)

static void stratum_buffer_append(struct stratum_ctx *sctx, const char *s)
{
	size_t old, snew;

	old = strlen(sctx->sockbuf);
	snew = old + strlen(s) + 1;
	if (snew >= sctx->sockbuf_size) {
		sctx->sockbuf_size = snew + (RBUFSIZE - (snew % RBUFSIZE));
		sctx->sockbuf = (char*)realloc(sctx->sockbuf, sctx->sockbuf_size);
	}
	strcpy(sctx->sockbuf + old, s);
}

char *stratum_recv_line(struct stratum_ctx *sctx)
{
	ssize_t len, buflen;
	char *tok, *sret = NULL;
	int timeout = opt_timeout;

	if (!sctx->sockbuf)
		return NULL;
	if (nebw_on)
		return nebw_recv_line(sctx);

	if (!strstr(sctx->sockbuf, "\n")) {
		bool ret = true;
		time_t rstart = time(NULL);
		if (!socket_full(sctx->sock, timeout)) {
			applog(LOG_ERR, "stratum_recv_line timed out");
			goto out;
		}
		do {
			char s[RBUFSIZE];
			ssize_t n;

			memset(s, 0, RBUFSIZE);
#if LIBCURL_VERSION_NUM >= 0x071202
			{
				size_t ngot = 0;
				CURLcode rc = curl_easy_recv(sctx->curl, s, RECVSIZE, &ngot);
				n = (ssize_t)ngot;
				if (rc == CURLE_OK && !n) {
					ret = false;
					break;
				}
				if (rc != CURLE_OK) {
					if (rc != CURLE_AGAIN || !socket_full(sctx->sock, 1)) {
						ret = false;
						break;
					}
				} else
					stratum_buffer_append(sctx, s);
			}
#else
			n = recv(sctx->sock, s, RECVSIZE, 0);
			if (!n) {
				ret = false;
				break;
			}
			if (n < 0) {
				if (!socket_blocks() || !socket_full(sctx->sock, 1)) {
					ret = false;
					break;
				}
			} else
				stratum_buffer_append(sctx, s);
#endif
		} while (time(NULL) - rstart < timeout && !strstr(sctx->sockbuf, "\n"));

		if (!ret) {
			if (opt_debug) applog(LOG_ERR, "stratum_recv_line failed");
			goto out;
		}
	}

	buflen = (ssize_t)strlen(sctx->sockbuf);
	tok = strtok(sctx->sockbuf, "\n");
	if (!tok) {
		applog(LOG_ERR, "stratum_recv_line failed to parse a newline-terminated string");
		goto out;
	}
	sret = strdup(tok);
	len = (ssize_t)strlen(sret);

	if (buflen > len + 1)
		memmove(sctx->sockbuf, sctx->sockbuf + len + 1, buflen - len + 1);
	else
		sctx->sockbuf[0] = '\0';

out:
	if (sret && opt_protocol)
		applog(LOG_DEBUG, "< %s", sret);
	return sret;
}

/* ---- NEB native work protocol: stratum+neb:// (TCP) and stratum+nebs:// (TLS) ----
 * The node's work service (NEB spec/node.md section 7.1, spec/combined-ticket.md
 * section 6), which pools such as AriaPool serve publicly. Frames are
 * LE32(length) || type || payload, length counting type and payload. The server
 * sends one Model frame per slot and then a Job; the miner names itself with
 * Hello ("address.worker"), reports shares of the job's reference header (zero
 * extranonce, time_start) with Share frames, which get no answer, and solutions
 * with Submit frames, answered by a Result frame. Each received frame becomes the
 * neb-pool/1 JSON line that the handlers below already parse, so the job, model
 * and scan code is shared with stratum+tcp://. */

#define NEBW_MAX_FRAME   2097152u   /* spec: length 1 .. 2 MiB */
#define NEBW_MAX_MODELS  2          /* NEB mainnet K */
#define NEBW_JOBS        16         /* block targets of recent jobs, for submit */
#define NEBW_PENDING     32         /* Submit frames waiting for their Result */

enum { NEBW_HELLO = 1, NEBW_JOB = 2, NEBW_SUBMIT = 4, NEBW_RESULT = 5, NEBW_SHARE = 6, NEBW_MODEL = 7 };

struct nebw_model { uint8_t dataset; uint8_t hash[32]; };

static unsigned char *nebw_buf;     /* received bytes; stratum thread only */
static size_t nebw_len, nebw_cap;
static struct nebw_model nebw_new[NEBW_MAX_MODELS], nebw_cur[NEBW_MAX_MODELS];
static int nebw_new_n, nebw_cur_n;
static bool nebw_new_overflow;
/* under stratum_work_lock: written by the stratum thread, read by miner threads */
static struct { bool valid; uint64_t id; uint8_t target[32]; } nebw_jobs[NEBW_JOBS];
static int nebw_jobs_next;
static uint32_t nebw_pending[NEBW_PENDING];
static int nebw_pending_n;
static uint32_t nebw_shares_sent;

static bool nebw_url(const char *url)
{
	return !strncasecmp(url, "stratum+neb://", 14) || !strncasecmp(url, "stratum+nebs://", 15);
}

/* new session: called under stratum_sock_lock */
static void nebw_reset(const char *url)
{
	nebw_on = nebw_url(url);
	nebw_len = 0;
	nebw_new_n = nebw_cur_n = 0;
	nebw_new_overflow = false;
	pthread_mutex_lock(&stratum_work_lock);
	memset(nebw_jobs, 0, sizeof(nebw_jobs));
	nebw_jobs_next = 0;
	nebw_pending_n = 0;
	pthread_mutex_unlock(&stratum_work_lock);
}

bool nebwork_active(void)
{
	return nebw_on;
}

static bool nebw_have_frame(void)
{
	if (nebw_len < 4) return false;
	const uint32_t len = le32dec(nebw_buf);
	return len == 0 || len > NEBW_MAX_FRAME || nebw_len >= 4 + (size_t)len;
}

static void nebw_put_varint(unsigned char *p, size_t *o, uint64_t v)
{
	if (v < 0xfd) { p[(*o)++] = (unsigned char)v; return; }
	if (v <= 0xffff) { p[(*o)++] = 0xfd; p[(*o)++] = (unsigned char)v; p[(*o)++] = (unsigned char)(v >> 8); return; }
	p[(*o)++] = 0xfe;
	le32enc(p + *o, (uint32_t)v);
	*o += 4;
}

/* bounded reads of one frame's payload; *ok goes false on a short frame */
struct nebw_rd { const unsigned char *p; size_t n, o; bool ok; };

static const unsigned char *nebw_take(struct nebw_rd *r, size_t n)
{
	if (!r->ok || r->n - r->o < n) { r->ok = false; return NULL; }
	r->o += n;
	return r->p + r->o - n;
}

static uint32_t nebw_u32(struct nebw_rd *r)
{
	const unsigned char *p = nebw_take(r, 4);
	return p ? le32dec(p) : 0;
}

static uint64_t nebw_varint(struct nebw_rd *r)
{
	const unsigned char *p = nebw_take(r, 1);
	if (!p) return 0;
	if (*p < 0xfd) return *p;
	if (*p == 0xfd) { p = nebw_take(r, 2); return p ? (uint64_t)p[0] | ((uint64_t)p[1] << 8) : 0; }
	if (*p == 0xfe) return nebw_u32(r);
	p = nebw_take(r, 8);
	return p ? ((uint64_t)le32dec(p + 4) << 32) | le32dec(p) : 0;
}

static void nebw_set_hex(json_t *o, const char *key, const unsigned char *p, size_t n)
{
	char *h = bin2hex(p, n);
	json_object_set_new(o, key, json_string(h ? h : ""));
	free(h);
}

static char *nebw_method_line(const char *method, json_t *params)
{
	json_t *v = json_object();
	char *s;
	json_object_set_new(v, "id", json_null());
	json_object_set_new(v, "method", json_string(method));
	json_object_set_new(v, "params", params);
	s = json_dumps(v, JSON_COMPACT);
	json_decref(v);
	return s;
}

/* Model: dataset (1) || weights_hash (32) || packed weights -> mining.set_model */
static char *nebw_model_line(const unsigned char *p, size_t n)
{
	json_t *params;
	char *w;

	if (n < 34) {
		applog(LOG_ERR, "NEB work protocol: short Model frame (%u bytes)", (unsigned)n);
		return NULL;
	}
	if (nebw_new_n < NEBW_MAX_MODELS) {
		nebw_new[nebw_new_n].dataset = p[0];
		memcpy(nebw_new[nebw_new_n].hash, p + 1, 32);
		nebw_new_n++;
	} else
		nebw_new_overflow = true;
	w = bin2hex(p + 33, n - 33);
	params = json_array();
	json_array_append_new(params, json_integer(p[0]));
	{
		char *h = bin2hex(p + 1, 32);
		json_array_append_new(params, json_string(h ? h : ""));
		free(h);
	}
	json_array_append_new(params, json_string(w ? w : ""));
	free(w);
	return nebw_method_line("mining.set_model", params);
}

/* Job -> mining.notify with the neb-pool/1 job object (spec/node.md 7.1 field order) */
static char *nebw_job_line(struct stratum_ctx *sctx, const unsigned char *p, size_t n)
{
	struct nebw_rd r = { p, n, 0, true };
	const unsigned char *parent, *target, *share_target, *cbp, *cbs, *branch, *shares_root;
	uint64_t id, cbp_n, cbs_n, branch_n;
	uint32_t version, time_start, time_window, bits, tx_count, height, expiry;
	unsigned clean, xn_size;
	json_t *j, *arr;
	char idstr[24];
	int i;

	id = nebw_u32(&r); id |= (uint64_t)nebw_u32(&r) << 32;
	{ const unsigned char *c = nebw_take(&r, 1); clean = c ? *c : 1; }
	version = nebw_u32(&r);
	parent = nebw_take(&r, 32);
	time_start = nebw_u32(&r);
	time_window = nebw_u32(&r);
	bits = nebw_u32(&r);
	target = nebw_take(&r, 32);
	share_target = nebw_take(&r, 32);
	cbp_n = nebw_varint(&r); cbp = cbp_n <= n ? nebw_take(&r, (size_t)cbp_n) : NULL;
	cbs_n = nebw_varint(&r); cbs = cbs_n <= n ? nebw_take(&r, (size_t)cbs_n) : NULL;
	{ const unsigned char *x = nebw_take(&r, 1); xn_size = x ? *x : 0; }
	branch_n = nebw_varint(&r);
	branch = (branch_n <= 4096) ? nebw_take(&r, (size_t)branch_n * 32) : NULL;
	tx_count = nebw_u32(&r);
	shares_root = nebw_take(&r, 32);
	height = nebw_u32(&r);
	expiry = nebw_u32(&r);
	if (!r.ok || r.o != r.n || !cbp || !cbs || branch_n > 4096 || xn_size < 1 || xn_size > 32) {
		applog(LOG_ERR, "NEB work protocol: malformed Job frame (%u bytes)", (unsigned)n);
		return NULL;
	}
	if (xn_size > sizeof(sctx->job.neb_xnonce2)) {
		applog(LOG_ERR, "NEB work protocol: extranonce of %u bytes not supported", xn_size);
		return NULL;
	}

	/* the models of a job are the Model frames since the job before it; a job
	 * with none keeps the previous job's models */
	if (nebw_new_overflow) {
		applog(LOG_ERR, "NEB work protocol: more than %d Model frames before a job", NEBW_MAX_MODELS);
		nebw_new_n = 0;
		nebw_new_overflow = false;
		return NULL;
	}
	if (nebw_new_n) {
		memcpy(nebw_cur, nebw_new, sizeof(nebw_cur));
		nebw_cur_n = nebw_new_n;
		nebw_new_n = 0;
	}

	j = json_object();
	sprintf(idstr, "%llu", (unsigned long long)id);
	json_object_set_new(j, "job_id", json_string(idstr));
	json_object_set_new(j, "clean", json_boolean(clean != 0));
	json_object_set_new(j, "version", json_integer(version));
	nebw_set_hex(j, "parent", parent, 32);
	json_object_set_new(j, "time_start", json_integer(time_start));
	json_object_set_new(j, "time_window", json_integer(time_window));
	json_object_set_new(j, "bits", json_integer(bits));
	nebw_set_hex(j, "target", target, 32);
	nebw_set_hex(j, "share_target", share_target, 32);
	nebw_set_hex(j, "coinbase_prefix", cbp, (size_t)cbp_n);
	nebw_set_hex(j, "coinbase_suffix", cbs, (size_t)cbs_n);
	arr = json_array();
	for (i = 0; i < (int)branch_n; i++) {
		char *h = bin2hex(branch + 32 * i, 32);
		json_array_append_new(arr, json_string(h ? h : ""));
		free(h);
	}
	json_object_set_new(j, "branch", arr);
	json_object_set_new(j, "tx_count", json_integer(tx_count));
	nebw_set_hex(j, "shares_root", shares_root, 32);
	json_object_set_new(j, "height", json_integer(height));
	json_object_set_new(j, "expiry", json_integer(expiry));
	if (nebw_cur_n == 1) {
		json_object_set_new(j, "slot", json_integer(nebw_cur[0].dataset));
		nebw_set_hex(j, "weights_hash", nebw_cur[0].hash, 32);
	} else if (nebw_cur_n > 1) {
		json_t *slots = json_array(), *hashes = json_array();
		for (i = 0; i < nebw_cur_n; i++) {
			char *h = bin2hex(nebw_cur[i].hash, 32);
			json_array_append_new(slots, json_integer(nebw_cur[i].dataset));
			json_array_append_new(hashes, json_string(h ? h : ""));
			free(h);
		}
		json_object_set_new(j, "slots", slots);
		json_object_set_new(j, "weights_hashes", hashes);
	}

	/* no subscribe here: the extranonce size comes with every job, and the
	 * coinbase holds no pool part (xnonce1) */
	pthread_mutex_lock(&stratum_work_lock);
	free(sctx->xnonce1);
	sctx->xnonce1 = NULL;
	sctx->xnonce1_size = 0;
	sctx->xnonce2_size = xn_size;
	nebw_jobs[nebw_jobs_next].valid = true;
	nebw_jobs[nebw_jobs_next].id = id;
	memcpy(nebw_jobs[nebw_jobs_next].target, target, 32);
	nebw_jobs_next = (nebw_jobs_next + 1) % NEBW_JOBS;
	pthread_mutex_unlock(&stratum_work_lock);

	arr = json_array();
	json_array_append_new(arr, j);
	return nebw_method_line("mining.notify", arr);
}

/* Result: accepted (1) || code (1) -> the JSON answer to the oldest pending Submit */
static char *nebw_result_line(const unsigned char *p, size_t n)
{
	static const char *codes[] = { "accepted", "bad submission", "bad header or proof of work",
		"block not connected", "unknown job" };
	uint32_t id;
	json_t *v;
	char *s;

	if (n < 2)
		return NULL;
	pthread_mutex_lock(&stratum_work_lock);
	if (!nebw_pending_n) {
		pthread_mutex_unlock(&stratum_work_lock);
		applog(LOG_WARNING, "NEB work protocol: Result without a pending submit (code %u)", p[1]);
		return NULL;
	}
	id = nebw_pending[0];
	memmove(nebw_pending, nebw_pending + 1, --nebw_pending_n * sizeof(nebw_pending[0]));
	pthread_mutex_unlock(&stratum_work_lock);

	v = json_object();
	json_object_set_new(v, "id", json_integer(id));
	json_object_set_new(v, "result", json_boolean(p[0] == 1));
	if (p[0] == 1)
		json_object_set_new(v, "error", json_null());
	else {
		json_t *e = json_array();
		json_array_append_new(e, json_integer(p[1]));
		json_array_append_new(e, json_string(p[1] < 5 ? codes[p[1]] : "rejected"));
		json_object_set_new(v, "error", e);
	}
	s = json_dumps(v, JSON_COMPACT);
	json_decref(v);
	return s;
}

/* append what the socket (or the TLS layer) holds now; -1 = closed or error */
static ssize_t nebw_fill(struct stratum_ctx *sctx)
{
	unsigned char tmp[16384];
	ssize_t total = 0;

	for (;;) {
		size_t got = 0;
		pthread_mutex_lock(&stratum_sock_lock);
		const CURLcode rc = sctx->curl ? curl_easy_recv(sctx->curl, tmp, sizeof(tmp), &got) : CURLE_RECV_ERROR;
		pthread_mutex_unlock(&stratum_sock_lock);
		if (rc == CURLE_AGAIN) break;
		if (rc != CURLE_OK || !got) return -1;
		const size_t n = got;
		if (nebw_len + (size_t)n > nebw_cap) {
			size_t cap = nebw_cap ? nebw_cap : 65536;
			unsigned char *b;
			while (cap < nebw_len + (size_t)n) cap *= 2;
			b = (unsigned char*)realloc(nebw_buf, cap);
			if (!b)
				return -1;
			nebw_buf = b;
			nebw_cap = cap;
		}
		memcpy(nebw_buf + nebw_len, tmp, (size_t)n);
		nebw_len += (size_t)n;
		total += n;
		if (nebw_have_frame()) break;
	}
	return total;
}

/* next frame as a JSON line; NULL on timeout, close or a bad stream */
static char *nebw_recv_line(struct stratum_ctx *sctx)
{
	time_t start = time(NULL);

	for (;;) {
		while (nebw_len >= 4) {
			uint32_t len = le32dec(nebw_buf);
			unsigned char type;
			char *line = NULL;

			if (len < 1 || len > NEBW_MAX_FRAME) {
				applog(LOG_ERR, "NEB work protocol: bad frame length %u", len);
				return NULL;
			}
			if (nebw_len < 4 + (size_t)len)
				break;
			type = nebw_buf[4];
			if (opt_protocol)
				applog(LOG_DEBUG, "< frame type %u, %u bytes", type, len - 1);
			switch (type) {
			case NEBW_MODEL:
				line = nebw_model_line(nebw_buf + 5, len - 1);
				if (!line) return NULL;
				break;
			case NEBW_JOB:
				line = nebw_job_line(sctx, nebw_buf + 5, len - 1);
				if (!line) return NULL;
				break;
			case NEBW_RESULT:
				line = nebw_result_line(nebw_buf + 5, len - 1);
				break;
			default:
				if (type < 1 || type > 7) {
					applog(LOG_ERR, "NEB work protocol: unknown frame type %u", type);
					return NULL;
				}
				break;   /* a miner-to-node type: ignore */
			}
			nebw_len -= 4 + (size_t)len;
			memmove(nebw_buf, nebw_buf + 4 + len, nebw_len);
			if (line)
				return line;
		}
		if (time(NULL) - start >= opt_timeout) {
			applog(LOG_ERR, "stratum_recv_line timed out");
			return NULL;
		}

		{
			ssize_t n = nebw_fill(sctx);
			if (n < 0) {
				if (opt_debug) applog(LOG_ERR, "stratum_recv_line failed");
				return NULL;
			}
			if (!n)
				socket_full(sctx->sock, 1);
		}
	}
}

static bool nebw_send(struct stratum_ctx *sctx, unsigned char type, const unsigned char *p, size_t n)
{
	unsigned char *f = (unsigned char*)malloc(5 + n);
	bool ok;

	if (!f)
		return false;
	le32enc(f, (uint32_t)(n + 1));
	f[4] = type;
	memcpy(f + 5, p, n);
	if (opt_protocol)
		applog(LOG_DEBUG, "> frame type %u, %u bytes", type, (unsigned)n);
	pthread_mutex_lock(&stratum_sock_lock);
	ok = send_bytes(sctx, (const char*)f, (ssize_t)(5 + n));
	pthread_mutex_unlock(&stratum_sock_lock);
	free(f);
	return ok;
}

/* Hello: version 1 || name; the pool reads the payout address from the name */
static bool nebw_hello(struct stratum_ctx *sctx, const char *user)
{
	size_t nl = strlen(user), o = 0;
	unsigned char *p = (unsigned char*)malloc(nl + 11);
	bool ok;

	if (!p)
		return false;
	p[o++] = 1; p[o++] = 0;
	nebw_put_varint(p, &o, nl);
	memcpy(p + o, user, nl);
	o += nl;
	ok = nebw_send(sctx, NEBW_HELLO, p, o);
	free(p);
	return ok;
}

/* one found nonce: a Share frame when the work is the job's reference header,
 * and a Submit frame when the ticket also meets the block target */
bool nebwork_submit(struct stratum_ctx *sctx, const struct work *work, uint32_t nonce,
	uint32_t sub_id, double sharediff)
{
	uint64_t id = strtoull(work->job_id + 8, NULL, 10);
	bool reference = true, solution = false, ok = true;
	unsigned char p[64];
	size_t o = 0;
	int i;

	for (i = 0; i < (int)work->xnonce2_len; i++)
		if (work->xnonce2[i])
			reference = false;
	pthread_mutex_lock(&stratum_work_lock);
	for (i = 0; i < NEBW_JOBS; i++)
		if (nebw_jobs[i].valid && nebw_jobs[i].id == id) {
			solution = sharediff >= nebhash_target_to_diff(nebw_jobs[i].target) * (1.0 - 1e-9);
			break;
		}
	pthread_mutex_unlock(&stratum_work_lock);

	if (reference) {
		le32enc(p, (uint32_t)id); le32enc(p + 4, (uint32_t)(id >> 32));
		le32enc(p + 8, nonce);
		ok = nebw_send(sctx, NEBW_SHARE, p, 12);
		if (ok) {
			nebw_shares_sent++;
			applog(LOG_INFO, "share %u sent (diff %.4g), the protocol does not answer shares",
				nebw_shares_sent, sharediff);
		}
	} else if (!solution && opt_debug)
		applog(LOG_DEBUG, "NEB work protocol: nonce %08x not on the reference header, not reportable", nonce);

	if (solution && ok && work->xnonce2_len <= 32) {
		o = 0;
		le32enc(p, (uint32_t)id); le32enc(p + 4, (uint32_t)(id >> 32)); o = 8;
		nebw_put_varint(p, &o, work->xnonce2_len);
		memcpy(p + o, work->xnonce2, work->xnonce2_len); o += work->xnonce2_len;
		le32enc(p + o, work->neb_ntime); o += 4;
		le32enc(p + o, nonce); o += 4;
		pthread_mutex_lock(&stratum_work_lock);
		if (nebw_pending_n == NEBW_PENDING) {
			pthread_mutex_unlock(&stratum_work_lock);
			applog(LOG_ERR, "NEB work protocol: too many pending block submissions");
			return false;
		}
		nebw_pending[nebw_pending_n++] = sub_id;
		pthread_mutex_unlock(&stratum_work_lock);
		submit_id_remember(sub_id, sharediff);
		gettimeofday(&sctx->tv_submit, NULL);
		applog(LOG_NOTICE, "block solution found, submitting (diff %.4g)", sharediff);
		ok = nebw_send(sctx, NEBW_SUBMIT, p, o);
		if (!ok) {
			pthread_mutex_lock(&stratum_work_lock);
			if (nebw_pending_n && nebw_pending[nebw_pending_n - 1] == sub_id)
				nebw_pending_n--;
			pthread_mutex_unlock(&stratum_work_lock);
		}
	}
	return ok;
}


#if LIBCURL_VERSION_NUM >= 0x071101 && LIBCURL_VERSION_NUM < 0x072d00
static curl_socket_t opensocket_grab_cb(void *clientp, curlsocktype purpose,
	struct curl_sockaddr *addr)
{
	curl_socket_t *sock = (curl_socket_t *)clientp;
	*sock = socket(addr->family, addr->socktype, addr->protocol);
	return *sock;
}
#endif

bool stratum_connect(struct stratum_ctx *sctx, const char *url)
{
	CURL *curl;
	int rc;

	pthread_mutex_lock(&stratum_sock_lock);
	if (sctx->curl)
		curl_easy_cleanup(sctx->curl);
	sctx->curl = curl_easy_init();
	if (!sctx->curl) {
		applog(LOG_ERR, "CURL initialization failed");
		pthread_mutex_unlock(&stratum_sock_lock);
		return false;
	}
	curl = sctx->curl;
	if (!sctx->sockbuf) {
		sctx->sockbuf = (char*)calloc(RBUFSIZE, 1);
		sctx->sockbuf_size = RBUFSIZE;
	}
	sctx->sockbuf[0] = '\0';
	nebw_reset(url);
	if (nebw_on && opt_algo != ALGO_NEBHASH) {
		applog(LOG_ERR, "NEB work protocol requires -a nebhash");
		nebw_on = false;
		pthread_mutex_unlock(&stratum_sock_lock);
		return false;
	}
	pthread_mutex_unlock(&stratum_sock_lock);

	if (url != sctx->url) {
		free(sctx->url);
		sctx->url = strdup(url);
	}
	free(sctx->curl_url);
	sctx->curl_url = (char*)malloc(strlen(url) + 1);
	/* libcurl speaks http:// and https:// only. Map the stratum schemes onto
	 * them so that CONNECT_ONLY gives us a TLS-wrapped socket for ssl/tcps. */
	{
		const char *sep = strstr(url, "://");
		bool is_tls = !strncasecmp(url, "https://", 8) ||
		              !strncasecmp(url, "stratum+ssl://", 14) ||
		              !strncasecmp(url, "stratum+tcps://", 15) ||
		              !strncasecmp(url, "stratum+nebs://", 15);
		sprintf(sctx->curl_url, "%s%s", is_tls ? "https" : "http",
		        sep ? sep : "://");
	}

	if (opt_protocol)
		curl_easy_setopt(curl, CURLOPT_VERBOSE, 1);
	curl_easy_setopt(curl, CURLOPT_URL, sctx->curl_url);
	curl_easy_setopt(curl, CURLOPT_FRESH_CONNECT, 1);
	curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, opt_timeout);
	curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, sctx->curl_err_str);
	curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1);
	curl_easy_setopt(curl, CURLOPT_TCP_NODELAY, 1);
	configure_pool_tls(curl, false);
	if (opt_proxy && opt_proxy_type != CURLPROXY_HTTP) {
		curl_easy_setopt(curl, CURLOPT_PROXY, opt_proxy);
		curl_easy_setopt(curl, CURLOPT_PROXYTYPE, opt_proxy_type);
	} else if (getenv("http_proxy")) {
		if (getenv("all_proxy"))
			curl_easy_setopt(curl, CURLOPT_PROXY, getenv("all_proxy"));
		else if (getenv("ALL_PROXY"))
			curl_easy_setopt(curl, CURLOPT_PROXY, getenv("ALL_PROXY"));
		else
			curl_easy_setopt(curl, CURLOPT_PROXY, "");
	}
#if LIBCURL_VERSION_NUM >= 0x070f06
	curl_easy_setopt(curl, CURLOPT_SOCKOPTFUNCTION, sockopt_keepalive_cb);
#endif
#if LIBCURL_VERSION_NUM >= 0x071101 && LIBCURL_VERSION_NUM < 0x072d00
	curl_easy_setopt(curl, CURLOPT_OPENSOCKETFUNCTION, opensocket_grab_cb);
	curl_easy_setopt(curl, CURLOPT_OPENSOCKETDATA, &sctx->sock);
#endif
	curl_easy_setopt(curl, CURLOPT_CONNECT_ONLY, 1);

	rc = curl_easy_perform(curl);
	if (rc) {
		applog(LOG_ERR, "Stratum connection failed: %s", sctx->curl_err_str);
		curl_easy_cleanup(curl);
		sctx->curl = NULL;
		return false;
	}

#if LIBCURL_VERSION_NUM >= 0x072d00
	curl_easy_getinfo(curl, CURLINFO_ACTIVESOCKET, &sctx->sock);
#elif LIBCURL_VERSION_NUM < 0x071101
	/* CURLINFO_LASTSOCKET is broken on Win64; only use it as a last resort */
	curl_easy_getinfo(curl, CURLINFO_LASTSOCKET, (long *)&sctx->sock);
#endif

	return true;
}

void stratum_free_job(struct stratum_ctx *sctx)
{
	pthread_mutex_lock(&stratum_work_lock);
	if (sctx->job.job_id) {
		free(sctx->job.job_id);
	}
	if (sctx->job.merkle_count) {
		for (int i = 0; i < sctx->job.merkle_count; i++) {
			free(sctx->job.merkle[i]);
			sctx->job.merkle[i] = NULL;
		}
		free(sctx->job.merkle);
	}
	free(sctx->job.coinbase);
	free(sctx->job.neb_branch);
	// xnonce2 is either inside coinbase or the job's own neb_xnonce2 array.
	memset(&(sctx->job.job_id), 0, sizeof(struct stratum_job));
	pthread_mutex_unlock(&stratum_work_lock);
}

/* Set while the control API drops the socket on purpose, so a manager stopping
 * a rig does not fabricate pool failures in the stat used to judge it. */
static bool stratum_disconnect_deliberate = false;

void stratum_disconnect_intentional(struct stratum_ctx *sctx)
{
	stratum_disconnect_deliberate = true;
	stratum_disconnect(sctx);
	stratum_disconnect_deliberate = false;
}

void stratum_disconnect(struct stratum_ctx *sctx)
{
	pthread_mutex_lock(&stratum_sock_lock);
	if (sctx->curl) {
		if (!stratum_disconnect_deliberate)
			pools[sctx->pooln].disconnects++;
		curl_easy_cleanup(sctx->curl);
		sctx->curl = NULL;
		if (sctx->sockbuf)
			sctx->sockbuf[0] = '\0';
		nebw_len = 0;
		// free(sctx->sockbuf);
		// sctx->sockbuf = NULL;
	}
	if (sctx->job.job_id) {
		stratum_free_job(sctx);
	}
	pthread_mutex_unlock(&stratum_sock_lock);
}

static const char *get_stratum_session_id(json_t *val)
{
	json_t *arr_val;
	int i, n;

	if (opt_algo == ALGO_NEBHASH && json_is_object(val))
		return json_string_value(json_object_get(val, "session"));

	arr_val = json_array_get(val, 0);
	if (!arr_val || !json_is_array(arr_val))
		return NULL;
	n = (int) json_array_size(arr_val);
	for (i = 0; i < n; i++) {
		const char *notify;
		json_t *arr = json_array_get(arr_val, i);
		if (!arr || !json_is_array(arr))
			break;
		notify = json_string_value(json_array_get(arr, 0));
		if (!notify)
			continue;
		if (!strcasecmp(notify, "mining.notify"))
			return json_string_value(json_array_get(arr, 1));
	}
	return NULL;
}

// ---------------------------------------------------------------------------
// Hoosat (HTN), htn-stratum-bridge dialect. See algos/hoohash/README.md.

// Share target of a bridge difficulty: target = 2^224 / diff as the bridge computes it
// (big.Float, 53-bit mantissa: its maxTarget constant rounds to 2^224), minus one so the
// miner never sends a share the bridge would call weak. LE words, target[7] = MSW.
void hoosat_diff_to_target(uint32_t *target, double diff)
{
	memset(target, 0, 32);
	if (!(diff > 0.0)) diff = 1.0;
	const double v = ldexp(1.0, 224) / diff;
	uint64_t w[4] = { 0, 0, 0, 0 };
	if (v < 1.0) return;
	if (v >= ldexp(1.0, 256)) {
		memset(target, 0xff, 32);
		return;
	}
	if (v < ldexp(1.0, 64)) {
		w[0] = (uint64_t)v;
	} else {
		const int e = ilogb(v);                      /* 64 <= e <= 255 */
		const uint64_t m = (uint64_t)ldexp(v, 63 - e); /* exact: v has <= 53 significant bits */
		const int sh = e - 63, q = sh / 64, r = sh % 64;
		w[q] = m << r;
		if (r && q + 1 < 4) w[q + 1] = m >> (64 - r);
	}
	for (int i = 0; i < 4; i++) {                    /* minus one */
		if (w[i]--) break;
	}
	for (int i = 0; i < 4; i++) {
		target[2 * i] = (uint32_t)w[i];
		target[2 * i + 1] = (uint32_t)(w[i] >> 32);
	}
}

// Wrap every bare JSON integer of 19+ digits in quotes (strings are left alone), so
// u64 values above 2^63 reach the parser as exact strings instead of failing it.
static char *hoosat_quote_big_ints(const char *s)
{
	const size_t n = strlen(s);
	char *o = (char*)malloc(2 * n + 1);
	if (!o) return NULL;
	size_t k = 0;
	bool instr = false, esc = false;
	for (size_t i = 0; i < n; i++) {
		const char c = s[i];
		if (instr) {
			o[k++] = c;
			if (esc) esc = false;
			else if (c == '\\') esc = true;
			else if (c == '"') instr = false;
			continue;
		}
		if (c == '"') { instr = true; o[k++] = c; continue; }
		const bool tok_start = (i == 0) || !(isdigit((unsigned char)s[i-1]) || s[i-1] == '-' ||
			s[i-1] == '.' || s[i-1] == 'e' || s[i-1] == 'E' || s[i-1] == '+');
		if (isdigit((unsigned char)c) && tok_start) {
			size_t j = i;
			while (j < n && isdigit((unsigned char)s[j])) j++;
			if (j - i >= 19 && (j >= n || (s[j] != '.' && s[j] != 'e' && s[j] != 'E'))) {
				o[k++] = '"';
				memcpy(o + k, s + i, j - i);
				k += j - i;
				o[k++] = '"';
				i = j - 1;
				continue;
			}
		}
		o[k++] = c;
	}
	o[k] = '\0';
	return o;
}

// One u64 from a JSON integer or a decimal string (as quoted above).
static bool hoosat_json_u64(json_t *v, uint64_t *out)
{
	if (json_is_integer(v)) {
		json_int_t x = json_integer_value(v);
		if (x < 0) return false;
		*out = (uint64_t)x;
		return true;
	}
	const char *t = json_string_value(v);
	if (!t || !*t || t[strspn(t, "0123456789")] != '\0') return false;
	errno = 0;
	*out = strtoull(t, NULL, 10);
	return errno != ERANGE;
}

// set_extranonce [hex]: the top bytes of every 64-bit nonce this session.
static bool hoosat_set_extranonce(struct stratum_ctx *sctx, json_t *params)
{
	const char *x = json_string_value(json_array_get(params, 0));
	if (!x) {
		applog(LOG_ERR, "Hoosat: set_extranonce without a hex string");
		return false;
	}
	if (!strncmp(x, "0x", 2)) x += 2;
	char buf[16];
	size_t len = strlen(x);
	if (len > 14 || strspn(x, "0123456789abcdefABCDEF") != len) {
		applog(LOG_ERR, "Hoosat: unsupported extranonce \"%s\" (at most 7 bytes)", x);
		return false;
	}
	/* An odd-length extranonce is a number: left-pad to whole bytes. */
	snprintf(buf, sizeof(buf), "%s%s", (len & 1) ? "0" : "", x);
	len = strlen(buf) / 2;
	const uint64_t prefix = len ? (uint64_t)strtoull(buf, NULL, 16) << (64 - 8 * len) : 0;

	pthread_mutex_lock(&stratum_work_lock);
	sctx->job.xhash_prefix = prefix;
	sctx->job.xhash_prefix_len = (uint8_t)len;
	pthread_mutex_unlock(&stratum_work_lock);

	if (opt_debug)
		applog(LOG_DEBUG, "Hoosat: extranonce %s (%u bytes)", buf, (unsigned)len);
	return true;
}

// mining.notify [job_id, [w0, w1, w2, w3], timestamp]: the pre-PoW hash as four u64 whose
// little-endian bytes are the hash, and the header time in ms. A bridge client named
// like BzMiner gets [job_id, "<80 hex>"] instead; accepted too (we never ask for it).
static bool hoosat_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	json_t *jid = json_array_get(params, 0);
	json_t *jh  = json_array_get(params, 1);
	char idbuf[32];
	const char *job_id = json_string_value(jid);
	if (!job_id && json_is_integer(jid)) {
		snprintf(idbuf, sizeof(idbuf), "%lld", (long long)json_integer_value(jid));
		job_id = idbuf;
	}
	uint8_t prePow[32];
	uint64_t ts = 0;

	if (!job_id || !*job_id || !jh) {
		applog(LOG_ERR, "Hoosat notify: expected [job_id, header, timestamp]");
		return false;
	}
	if (json_is_array(jh)) {
		if (json_array_size(jh) != 4 || !hoosat_json_u64(json_array_get(params, 2), &ts)) {
			applog(LOG_ERR, "Hoosat notify: expected 4 header words and a timestamp");
			return false;
		}
		for (int k = 0; k < 4; k++) {
			uint64_t w;
			if (!hoosat_json_u64(json_array_get(jh, k), &w)) {
				applog(LOG_ERR, "Hoosat notify: header word %d is not a u64", k);
				return false;
			}
			for (int b = 0; b < 8; b++)
				prePow[8 * k + b] = (uint8_t)(w >> (8 * b));
		}
	} else {
		/* 64 hex of the hash bytes in order, then the timestamp's LE bytes as 16 hex */
		const char *hx = json_string_value(jh);
		uint8_t tsle[8];
		if (!hx || strlen(hx) != 80 || !hex2bin(prePow, hx, 32) || !hex2bin(tsle, hx + 64, 8)) {
			applog(LOG_ERR, "Hoosat notify: invalid header");
			return false;
		}
		for (int b = 0; b < 8; b++)
			ts |= (uint64_t)tsle[b] << (8 * b);
	}

	if (ts > INT64_MAX) return false;
	char *new_job_id = strdup(job_id);
	if (!new_job_id) return false;
	pthread_mutex_lock(&stratum_work_lock);
	free(sctx->job.job_id);
	sctx->job.job_id = new_job_id;
	memcpy(sctx->job.kawpow_header, prePow, 32);
	sctx->job.hoosat_ts = (int64_t)ts;
	sctx->job.is_kawpow = false;
	memset(sctx->job.ntime, 0, 4);
	sctx->job.height = 0;
	sctx->job.clean = true;
	sctx->job.diff = sctx->next_diff;

	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

static bool stratum_parse_extranonce(struct stratum_ctx *sctx, json_t *params, int pndx)
{
	const char* xnonce1;
	int xn2_size;

	/* neb-pool/1 answers mining.subscribe with an object, not the usual array. */
	if (opt_algo == ALGO_NEBHASH && json_is_object(params)) {
		xnonce1 = json_string_value(json_object_get(params, "extranonce1"));
		xn2_size = (int) json_integer_value(json_object_get(params, "extranonce2_size"));
	} else if (opt_algo == ALGO_XHASH && json_is_object(params)) {
		/* EthereumStratum-style pools (miningcore-xhash) answer mining.subscribe
		 * with {"mining_notify":{...},"extranonce":"<hex>"}. */
		xnonce1 = json_string_value(json_object_get(params, "extranonce"));
		xn2_size = 8; /* overwritten by the algo-specific branch below */
	} else {
		xnonce1 = json_string_value(json_array_get(params, pndx));
		xn2_size = (int) json_integer_value(json_array_get(params, pndx+1));
	}
	if (!xnonce1) {
		applog(LOG_ERR, "Failed to get extranonce1");
		goto out;
	}
	if (opt_algo == ALGO_VERUS) {
		/* the miner owns the rest of the 32-byte nNonce, whatever the pool
		 * declares; only 7 extranonce1 bytes reach the hashed nonce space */
		int xn1_size = (int)strlen(xnonce1) / 2;
		if (xn1_size < 1 || xn1_size > 7) {
			applog(LOG_ERR, "verus: unsupported extranonce1 size %d (1..7)", xn1_size);
			goto out;
		}
		xn2_size = 32 - xn1_size;
		goto skip_n2;
	}
	if (!xn2_size) {
		char algo[64] = { 0 };
		get_currentalgo(algo, sizeof(algo));
		if (strcmp(algo, "equihash") == 0) {
			int xn1_size = (int)strlen(xnonce1) / 2;
			xn2_size = 32 - xn1_size;
			if (xn1_size < 4 || xn1_size > 12) {
				// This miner iterates the nonces at data32[30]
				applog(LOG_ERR, "Unsupported extranonce size of %d (12 maxi)", xn1_size);
				goto out;
			}
			goto skip_n2;
		} else if (is_progpow_algo(opt_algo)) {
			// ProgPoW/XHash subscribe reply is [null, extranonce1] with no
			// xnonce2 size; extranonce1 is the leading part of the 8-byte nonce.
			// XHash uses up to 7 prefix bytes, ProgPoW only the top 2.
			int xn1_size = (int)strlen(xnonce1) / 2;
			int max_prefix = (opt_algo == ALGO_XHASH) ? 7 : 6;
			if (xn1_size < 1 || xn1_size > max_prefix) {
				applog(LOG_ERR, "ProgPoW/XHash: unsupported extranonce prefix size %d", xn1_size);
				goto out;
			}
			xn2_size = 8 - xn1_size;
			goto skip_n2;
		} else {
			applog(LOG_ERR, "Failed to get extranonce2_size");
			goto out;
		}
	}
	if (xn2_size < 2 || xn2_size > 16) {
		applog(LOG_ERR, "Failed to get valid n2size in parse_extranonce (%d)", xn2_size);
		goto out;
	}
skip_n2:
	pthread_mutex_lock(&stratum_work_lock);
	if (sctx->xnonce1)
		free(sctx->xnonce1);
	sctx->xnonce1_size = strlen(xnonce1) / 2;
	sctx->xnonce1 = (uchar*) calloc(1, sctx->xnonce1_size);
	if (unlikely(!sctx->xnonce1)) {
		applog(LOG_ERR, "Failed to alloc xnonce1");
		pthread_mutex_unlock(&stratum_work_lock);
		goto out;
	}
	hex2bin(sctx->xnonce1, xnonce1, sctx->xnonce1_size);
	sctx->xnonce2_size = xn2_size;
	pthread_mutex_unlock(&stratum_work_lock);

	if (pndx == 0 && opt_debug) /* pool dynamic change */
		applog(LOG_DEBUG, "Stratum set nonce %s with extranonce2 size=%d",
			xnonce1, xn2_size);

	return true;
out:
	return false;
}

bool stratum_subscribe(struct stratum_ctx *sctx)
{
	char *s, *sret = NULL;
	const char *sid;
	json_t *val = NULL, *res_val, *err_val;
	json_error_t err;
	bool ret = false, retry = false;

	if (sctx->rpc2 || opt_algo == ALGO_PROGPOWZ) return true;
	/* Pearl pools have no subscribe step (it answers error 20); authorize opens the session */
	if (opt_algo == ALGO_PEARLHASH) return true;
	/* NEB work protocol: no subscribe; the server sends models and a job on
	 * connect, and every job carries its extranonce size */
	if (nebw_on) {
		if (!nebhash_dataset_loaded()) {
			applog(LOG_ERR, "Nebhash: load neb-datasets.bin first (--neb-dataset)");
			return false;
		}
		pthread_mutex_lock(&stratum_work_lock);
		sctx->neb_has_pool_target = false;
		free(sctx->xnonce1);
		sctx->xnonce1 = NULL;
		sctx->xnonce1_size = 0;
		sctx->xnonce2_size = 0;
		pthread_mutex_unlock(&stratum_work_lock);
		return true;
	}
	if (opt_algo == ALGO_NEBHASH) {
		pthread_mutex_lock(&stratum_work_lock);
		sctx->neb_has_pool_target = false;
		pthread_mutex_unlock(&stratum_work_lock);
	}

start:
	const char *ua = opt_user_agent ? opt_user_agent : USER_AGENT;
	s = (char*)malloc(128 + strlen(ua) + (sctx->session_id ? strlen(sctx->session_id) : 0));
	if (opt_algo == ALGO_NEBHASH)
		sprintf(s, "{\"id\": 1, \"method\": \"mining.subscribe\", \"params\": [\"%s\", \"neb-pool/1\"]}", ua);
	else if (opt_algo == ALGO_XHASH || opt_algo == ALGO_HOOSAT)
		/* EthereumStratum/1.0.0 identifies itself in the subscribe params. */
		sprintf(s, "{\"id\": 1, \"method\": \"mining.subscribe\", \"params\": [\"%s\", \"EthereumStratum/1.0.0\"]}", ua);
	else if (retry)
		sprintf(s, "{\"id\": 1, \"method\": \"mining.subscribe\", \"params\": []}");
	else if (sctx->session_id)
		sprintf(s, "{\"id\": 1, \"method\": \"mining.subscribe\", \"params\": [\"%s\", \"%s\"]}", ua, sctx->session_id);
	else
		sprintf(s, "{\"id\": 1, \"method\": \"mining.subscribe\", \"params\": [\"%s\"]}", ua);

	if (!stratum_send_line(sctx, s))
		goto out;

	if (!socket_full(sctx->sock, 10)) {
		applog(LOG_ERR, "stratum_subscribe timed out");
		goto out;
	}

	sret = stratum_recv_line(sctx);
	if (!sret)
		goto out;

	val = JSON_LOADS(sret, &err);
	free(sret);
	sret = NULL;
	if (!val) {
		applog(LOG_ERR, "JSON decode failed(%d): %s", err.line, err.text);
		goto out;
	}

	if (json_integer_value(json_object_get(val, "id")) != 1) {
		applog(LOG_WARNING, "Stratum subscribe answer id is not correct!");
	}

	res_val = json_object_get(val, "result");
	err_val = json_object_get(val, "error");

	if (!res_val || json_is_null(res_val) ||
	    (err_val && !json_is_null(err_val))) {
		if (opt_debug || retry) {
			free(s);
			if (err_val)
				s = json_dumps(err_val, JSON_INDENT(3));
			else
				s = strdup("(unknown reason)");
			applog(LOG_ERR, "JSON-RPC call failed: %s", s);
		}
		goto out;
	}

	/* neb-pool/1 pins the dataset by its BLAKE3 hash: mining without the exact
	 * file produces no accepted shares, so refuse the session early. */
	if (opt_algo == ALGO_NEBHASH) {
		const char *dh = json_string_value(json_object_get(res_val, "dataset_hash"));
		const char *cid = json_string_value(json_object_get(res_val, "chain_id"));
		uint8_t expected[32], actual[32];

		if (!nebhash_dataset_loaded()) {
			applog(LOG_ERR, "Nebhash: load neb-datasets.bin first (--neb-dataset)");
			goto out;
		}
		if (!dh || strlen(dh) != 64 || !hex2bin(actual, dh, 32)) {
			applog(LOG_ERR, "Nebhash: subscribe has no valid dataset_hash");
			goto out;
		}
		nebhash_dataset_hash(expected);
		if (memcmp(expected, actual, 32)) {
			applog(LOG_ERR, "Nebhash: pool dataset hash does not match the local file");
			goto out;
		}
		if (cid && opt_debug)
			applog(LOG_DEBUG, "Nebhash chain id: %s", cid);
	}

	if (opt_algo == ALGO_HOOSAT) {
		/* htn-stratum-bridge answers [true, "EthereumStratum/1.0.0"]: no extranonce
		 * here. A bridge that uses one sends set_extranonce after authorize. */
		pthread_mutex_lock(&stratum_work_lock);
		free(sctx->xnonce1);
		sctx->xnonce1 = NULL;
		sctx->xnonce1_size = 0;
		sctx->xnonce2_size = 0;
		sctx->job.xhash_prefix = 0;
		sctx->job.xhash_prefix_len = 0;
		pthread_mutex_unlock(&stratum_work_lock);
	}
	// sid is param 1, extranonce params are 2 and 3
	else if (!stratum_parse_extranonce(sctx, res_val, 1)) {
		goto out;
	}

	ret = true;

	// session id (optional)
	sid = opt_algo == ALGO_HOOSAT ? NULL : get_stratum_session_id(res_val);
	if (opt_debug && sid)
		applog(LOG_DEBUG, "Stratum session id: %s", sid);

	pthread_mutex_lock(&stratum_work_lock);
	if (sctx->session_id)
		free(sctx->session_id);
	sctx->session_id = sid ? strdup(sid) : NULL;
	sctx->next_diff = 1.0;
	pthread_mutex_unlock(&stratum_work_lock);

out:
	free(s);
	if (val)
		json_decref(val);

	if (!ret) {
		if (sret && !retry) {
			retry = true;
			goto start;
		}
	}

	return ret;
}

extern bool opt_extranonce;

bool progpowz_stratum_get_work(struct stratum_ctx *sctx)
{
	char request[] = "{\"id\":3,\"method\":\"eth_getWork\",\"params\":[]}";
	return stratum_send_line(sctx, request);
}

bool stratum_authorize(struct stratum_ctx *sctx, const char *user, const char *pass)
{
	json_t *val = NULL, *res_val, *err_val;
	char *s, *sret;
	json_error_t err;
	bool ret = false;

	if (sctx->rpc2)
		return rpc2_stratum_authorize(sctx, user, pass);

	if (nebw_on) return nebw_hello(sctx, user);

	if (opt_algo == ALGO_PROGPOWZ) {
		const char *worker = strchr(user, '.');
		const size_t wallet_len = worker ? (size_t)(worker - user) : strlen(user);
		json_t *request = json_pack("{s:i,s:s,s:[s#,s]}", "id", 2,
			"method", "eth_submitLogin", "params", user, (int)wallet_len, pass);
		if (!request)
			return false;
		if (worker && worker[1])
			json_object_set_new(request, "worker", json_string(worker + 1));
		s = json_dumps(request, JSON_COMPACT);
		json_decref(request);
		if (!s)
			return false;
	} else if (opt_algo == ALGO_PEARLHASH) {
		/* named params; the pool splits "wallet.worker" itself */
		const char *ua = opt_user_agent ? opt_user_agent : USER_AGENT;
		s = (char*)malloc(128 + strlen(user) + strlen(pass) + strlen(ua));
		sprintf(s, "{\"id\": 2, \"method\": \"mining.authorize\", \"params\": "
			"{\"wallet\": \"%s\", \"pass\": \"%s\", \"agent\": \"%s\"}}", user, pass, ua);
	} else {
		s = (char*)malloc(80 + strlen(user) + strlen(pass));
		sprintf(s, "{\"id\": 2, \"method\": \"mining.authorize\", \"params\": [\"%s\", \"%s\"]}",
		        user, pass);
	}

	if (!stratum_send_line(sctx, s))
		goto out;

	while (1) {
		sret = stratum_recv_line(sctx);
		if (!sret)
			goto out;
		if (!stratum_handle_method(sctx, sret))
			break;
		free(sret);
	}

	val = JSON_LOADS(sret, &err);
	free(sret);
	if (!val) {
		applog(LOG_ERR, "JSON decode failed(%d): %s", err.line, err.text);
		goto out;
	}

	if (json_integer_value(json_object_get(val, "id")) != 2) {
		applog(LOG_WARNING, "Stratum authorize answer id is not correct!");
	}
	res_val = json_object_get(val, "result");
	err_val = json_object_get(val, "error");

	if (!res_val || json_is_false(res_val) ||
	    (opt_algo == ALGO_PROGPOWZ && !json_is_true(res_val)) ||
	    (err_val && !json_is_null(err_val)))  {
		applog(LOG_ERR, "Stratum authentication failed");
		goto out;
	}

	sctx->tm_connected = time(NULL);
	if (opt_algo == ALGO_PROGPOWZ) {
		ret = progpowz_stratum_get_work(sctx);
		goto out;
	}
	ret = true;

	/* Pearl jobs carry no extranonce */
	if (!opt_extranonce || opt_algo == ALGO_PEARLHASH || opt_algo == ALGO_NEBHASH || opt_algo == ALGO_HOOSAT)
		goto out;

	// subscribe to extranonce (optional)
	sprintf(s, "{\"id\": 3, \"method\": \"mining.extranonce.subscribe\", \"params\": []}");

	if (!stratum_send_line(sctx, s))
		goto out;

	// reduced timeout to handle pools ignoring this method without answer (like xpool.ca)
	if (!socket_full(sctx->sock, 1)) {
		if (opt_debug)
			applog(LOG_DEBUG, "stratum extranonce subscribe timed out");
		goto out;
	}

	sret = stratum_recv_line(sctx);
	if (sret) {
		json_t *extra = JSON_LOADS(sret, &err);
		if (!extra) {
			applog(LOG_WARNING, "JSON decode failed(%d): %s", err.line, err.text);
		} else {
			if (json_integer_value(json_object_get(extra, "id")) != 3) {
				// we receive a standard method if extranonce is ignored
				if (!stratum_handle_method(sctx, sret))
					applog(LOG_WARNING, "Stratum extranonce answer id was not correct!");
			} else {
				res_val = json_object_get(extra, "result");
				if (opt_debug && (!res_val || json_is_false(res_val)))
					applog(LOG_DEBUG, "extranonce subscribe not supported");
			}
			json_decref(extra);
		}
		free(sret);
	}

out:
	free(s);
	if (val)
		json_decref(val);

	return ret;
}

/**
 * Extract bloc height     L H... here len=3, height=0x1333e8
 * "...0000000000ffffffff2703e83313062f503253482f043d61105408"
 */
static uint32_t getblocheight(struct stratum_ctx *sctx)
{
	uint32_t height = 0;
	uint8_t hlen = 0, *p, *m;

	// find 0xffff tag
	p = (uint8_t*) sctx->job.coinbase + 32;
	m = p + 128;
	while (*p != 0xff && p < m) p++;
	while (*p == 0xff && p < m) p++;
	if (*(p-1) == 0xff && *(p-2) == 0xff) {
		p++; hlen = *p;
		p++; height = le16dec(p);
		p += 2;
		switch (hlen) {
			case 4:
				height += 0x10000UL * le16dec(p);
				break;
			case 3:
				height += 0x10000UL * (*p);
				break;
		}
	}
	return height;
}

// Veil SHA256Dv bespoke mining.notify. The pool has already done stage-1 and
// sends a finished midstate + merkle root, so there is no coinbase/extranonce.
// Params: [job_id, version, midstate_hex, merkle_hex, _, ntime, nbits_hex,
//          nonce_hi, clean, height, tx_count].
static bool sha256dv_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	if (!params || !json_is_array(params) || json_array_size(params) < 11) {
		applog(LOG_ERR, "SHA256Dv notify: expected >= 11 params");
		return false;
	}

	json_t *j_job_id = json_array_get(params, 0);
	json_t *j_ver    = json_array_get(params, 1);
	json_t *j_mid    = json_array_get(params, 2);
	json_t *j_mrk    = json_array_get(params, 3);
	json_t *j_ntime  = json_array_get(params, 5);
	json_t *j_nbits  = json_array_get(params, 6);
	json_t *j_nonhi  = json_array_get(params, 7);
	json_t *j_clean  = json_array_get(params, 8);
	json_t *j_height = json_array_get(params, 9);

	if (!json_is_string(j_job_id) || !json_is_integer(j_ver) ||
	    !json_is_string(j_mid)    || !json_is_string(j_mrk)  ||
	    !json_is_integer(j_ntime) || !json_is_string(j_nbits) ||
	    !json_is_integer(j_nonhi)) {
		applog(LOG_ERR, "SHA256Dv notify: invalid parameters");
		return false;
	}

	const char *job_id       = json_string_value(j_job_id);
	const char *midstate_hex = json_string_value(j_mid);
	const char *merkle_hex   = json_string_value(j_mrk);
	const char *nbits_hex    = json_string_value(j_nbits);
	uint32_t version  = (uint32_t) json_integer_value(j_ver);
	uint32_t ntime    = (uint32_t) json_integer_value(j_ntime);
	uint32_t nonce_hi = (uint32_t) json_integer_value(j_nonhi);

	if (strlen(midstate_hex) != 64 || strlen(merkle_hex) != 64 || strlen(nbits_hex) != 8) {
		applog(LOG_ERR, "SHA256Dv notify: bad field length");
		return false;
	}

	pthread_mutex_lock(&stratum_work_lock);

	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);

	// version stored little-endian (recovered as an integer in stratum_gen_work)
	sctx->job.version[0] =  version        & 0xff;
	sctx->job.version[1] = (version >> 8)  & 0xff;
	sctx->job.version[2] = (version >> 16) & 0xff;
	sctx->job.version[3] = (version >> 24) & 0xff;

	hex2bin(sctx->job.veil_midstate_be, midstate_hex, 32);
	hex2bin(sctx->job.veil_merkle_be,   merkle_hex,   32);
	hex2bin(sctx->job.nbits,            nbits_hex,    4);

	sctx->job.veil_ntime    = ntime;
	sctx->job.veil_nonce_hi = nonce_hi;
	sctx->job.veil_sha256dv = true;
	sctx->job.clean         = j_clean ? json_is_true(j_clean) : true;
	if (json_is_integer(j_height))
		sctx->job.height = (uint32_t) json_integer_value(j_height);
	sctx->job.diff = sctx->next_diff;

	pthread_mutex_unlock(&stratum_work_lock);

	return true;
}

// Zano EthProxy work: [header hash, epoch seed, target, height].
static bool progpowz_stratum_work(struct stratum_ctx *sctx, json_t *params, size_t offset)
{
	const char *header = json_string_value(json_array_get(params, offset + 0));
	const char *seed = json_string_value(json_array_get(params, offset + 1));
	const char *target = json_string_value(json_array_get(params, offset + 2));
	json_t *height_value = json_array_get(params, offset + 3);
	if (!header || !seed || !target)
		return false;

	if (!strncmp(header, "0x", 2)) header += 2;
	if (!strncmp(seed, "0x", 2)) seed += 2;
	if (!strncmp(target, "0x", 2)) target += 2;
	const char hex_digits[] = "0123456789abcdefABCDEF";
	const size_t target_len = strlen(target);
	if (strlen(header) != 64 || strspn(header, hex_digits) != 64 ||
	    strlen(seed) != 64 || strspn(seed, hex_digits) != 64 ||
	    !target_len || target_len > 64 || strspn(target, hex_digits) != target_len)
		return false;

	json_int_t height = -1;
	if (json_is_integer(height_value))
		height = json_integer_value(height_value);
	else if (const char *height_text = json_string_value(height_value)) {
		const bool hex = !strncmp(height_text, "0x", 2);
		const char *digits = hex ? height_text + 2 : height_text;
		if (!*digits || digits[strspn(digits, hex ? hex_digits : "0123456789")])
			return false;
		const unsigned long value = strtoul(digits, NULL, hex ? 16 : 10);
		if (value > INT32_MAX)
			return false;
		height = value;
	}
	if (height < 0 || height > INT32_MAX)
		return false;

	char padded_target[65];
	memset(padded_target, '0', 64 - target_len);
	memcpy(padded_target + 64 - target_len, target, target_len + 1);

	unsigned char header_bin[32], seed_bin[32], target_bin[32];
	if (!hex2bin(header_bin, header, 32) || !hex2bin(seed_bin, seed, 32) ||
	    !hex2bin(target_bin, padded_target, 32))
		return false;

	char *job_id = strdup(header);
	if (!job_id)
		return false;
	pthread_mutex_lock(&stratum_work_lock);
	free(sctx->job.job_id);
	sctx->job.job_id = job_id;
	memcpy(sctx->job.kawpow_header, header_bin, 32);
	memcpy(sctx->job.kawpow_seed, seed_bin, 32);
	memcpy(sctx->job.kawpow_target, target_bin, 32);
	memset(sctx->job.nbits, 0, sizeof(sctx->job.nbits));
	sctx->job.kawpow_prefix = 0;
	sctx->job.xhash_prefix = 0;
	sctx->job.xhash_prefix_len = 0;
	sctx->job.is_kawpow = true;
	sctx->job.clean = true;
	sctx->job.height = (uint32_t)height;
	sctx->job.diff = kawpow_target_to_diff(target_bin);
	pthread_mutex_unlock(&stratum_work_lock);

	return true;
}

// KawPoW (Ravencoin) ethproxy mining.notify. The pool supplies a finished
// ProgPoW header_hash + seed_hash + 256-bit share target; there is no coinbase.
// Params: [job_id, header_hash(64hex), seed_hash(64hex), target(64hex),
//          clean(bool), height(int), nbits_hex].
static bool kawpow_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	if (!params || !json_is_array(params) || json_array_size(params) < 5) {
		applog(LOG_ERR, "KawPoW/XHash notify: expected >= 5 params");
		return false;
	}

	const char *job_id = json_string_value(json_array_get(params, 0));
	const char *hh     = json_string_value(json_array_get(params, 1));
	const char *seed   = json_string_value(json_array_get(params, 2));
	const char *target = json_string_value(json_array_get(params, 3));
	json_t *j_clean    = json_array_get(params, 4);
	json_t *j_height   = json_array_get(params, 5);
	const char *nbits  = json_string_value(json_array_get(params, 6));

	/* EthereumStratum-flavoured pools prefix hashes with 0x. */
	if (hh     && !strncmp(hh,     "0x", 2)) hh     += 2;
	if (seed   && !strncmp(seed,   "0x", 2)) seed   += 2;
	if (target && !strncmp(target, "0x", 2)) target += 2;

	if (!job_id || !hh || !seed || !target ||
	    strlen(hh) != 64 || strlen(seed) != 64 || strlen(target) != 64) {
		applog(LOG_ERR, "KawPoW notify: invalid parameters");
		return false;
	}

	pthread_mutex_lock(&stratum_work_lock);

	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);

	hex2bin(sctx->job.kawpow_header, hh,     32);
	hex2bin(sctx->job.kawpow_seed,   seed,   32);
	hex2bin(sctx->job.kawpow_target, target, 32);  // 256-bit, MSB first

	if (nbits && strlen(nbits) == 8)
		hex2bin(sctx->job.nbits, nbits, 4);

	// The 2- (or 3-) byte nonce prefix from subscribe (sctx->xnonce1).
	uint16_t prefix = 0;
	if (sctx->xnonce1 && sctx->xnonce1_size >= 2)
		prefix = ((uint16_t)sctx->xnonce1[0] << 8) | sctx->xnonce1[1];
	else if (sctx->xnonce1 && sctx->xnonce1_size == 1)
		prefix = (uint16_t)sctx->xnonce1[0] << 8;
	sctx->job.kawpow_prefix = prefix;

	// XHash takes the full (up to 7-byte) extranonce as the top bits of its
	// 64-bit nonce; the remaining low bits are scanned by the miner thread.
	uint64_t xhash_prefix = 0;
	unsigned xhash_len = 0;
	if (sctx->xnonce1 && sctx->xnonce1_size > 0) {
		xhash_len = (unsigned)sctx->xnonce1_size;
		if (xhash_len > 7) xhash_len = 7;
		for (unsigned i = 0; i < xhash_len; ++i)
			xhash_prefix |= ((uint64_t)sctx->xnonce1[i]) << (56 - 8 * i);
	}
	sctx->job.xhash_prefix = xhash_prefix;
	sctx->job.xhash_prefix_len = (uint8_t)xhash_len;

	sctx->job.is_kawpow = true;
	sctx->job.clean = j_clean ? json_is_true(j_clean) : true;
	if (json_is_integer(j_height))
		sctx->job.height = (uint32_t) json_integer_value(j_height);
	// These pools carry the share difficulty in the 256-bit target, not in a
	// numeric mining.set_difficulty; derive it so displays/stats aren't stuck at 1.
	sctx->job.diff = kawpow_target_to_diff(sctx->job.kawpow_target);

	pthread_mutex_unlock(&stratum_work_lock);

	return true;
}

// XHash (EthereumStratum dialect) mining.notify:
//   [job_id, seed_hash, header_hash, clean(bool), height?]
// Hash strings may carry an optional 0x prefix; height may be a number or
// a 0x-prefixed hex string (rplant). The share target comes from
// mining.set_difficulty, not from notify.
static bool xhash_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	if (!params || !json_is_array(params) || json_array_size(params) < 4) {
		applog(LOG_ERR, "XHash notify: expected >= 4 params");
		return false;
	}

	const char *job_id = json_string_value(json_array_get(params, 0));
	const char *seed   = json_string_value(json_array_get(params, 1));
	const char *hh     = json_string_value(json_array_get(params, 2));
	json_t *j_clean    = json_array_get(params, 3);
	json_t *j_height   = json_array_get(params, 4);

	if (!job_id || !hh || !seed)
		return false;

	/* Skip optional 0x prefix. */
	if (!strncmp(seed, "0x", 2)) seed += 2;
	if (!strncmp(hh,   "0x", 2)) hh   += 2;
	if (strlen(seed) != 64 || strlen(hh) != 64) {
		applog(LOG_ERR, "XHash notify: invalid seed/header hash length");
		return false;
	}

	/* Placeholder notify in some subscribe replies (and keepalives) carry
	 * all-zero hashes. Such a seed maps to epoch 0 but is not real work;
	 * adopting it would needlessly rebuild the DAG. */
	bool zero_seed = true, zero_header = true;
	for (int i = 0; i < 64; i++) {
		if (seed[i] != '0') { zero_seed = false; break; }
	}
	for (int i = 0; i < 64; i++) {
		if (hh[i] != '0') { zero_header = false; break; }
	}
	if (zero_seed && zero_header) {
		if (opt_debug) applog(LOG_DEBUG, "XHash: ignoring placeholder notify (zero hashes)");
		return true;
	}

	pthread_mutex_lock(&stratum_work_lock);

	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);

	hex2bin(sctx->job.kawpow_header, hh,   32);
	hex2bin(sctx->job.kawpow_seed,   seed, 32);
	// kawpow_target is set by xhash_stratum_set_difficulty(); leave it intact.

	// Full extranonce prefix (up to 7 bytes) as top bits of the 64-bit nonce.
	uint64_t xhash_prefix = 0;
	unsigned xhash_len = 0;
	if (sctx->xnonce1 && sctx->xnonce1_size > 0) {
		xhash_len = (unsigned)sctx->xnonce1_size;
		if (xhash_len > 7) xhash_len = 7;
		for (unsigned i = 0; i < xhash_len; ++i)
			xhash_prefix |= ((uint64_t)sctx->xnonce1[i]) << (56 - 8 * i);
	}
	sctx->job.xhash_prefix = xhash_prefix;
	sctx->job.xhash_prefix_len = (uint8_t)xhash_len;

	sctx->job.is_kawpow = true;
	sctx->job.clean = j_clean ? json_is_true(j_clean) : true;
	/* Some pools (rplant) add height as a 5th param; others omit it. The
	 * epoch is derived from the seed, so height is only a fallback. */
	sctx->job.height = 0;
	if (json_is_integer(j_height))
		sctx->job.height = (uint32_t)json_integer_value(j_height);
	else if (json_is_string(j_height)) {
		const char *hs = json_string_value(j_height);
		if (hs && !strncmp(hs, "0x", 2)) hs += 2;
		if (hs) sctx->job.height = (uint32_t)strtoul(hs, NULL, 16);
	}
	sctx->job.diff = sctx->next_diff;

	pthread_mutex_unlock(&stratum_work_lock);

	return true;
}

// KawPoW mining.set_target: pool pushes the 256-bit share target (64 hex, MSB
// first). Store it so it applies even before/without a fresh notify. Unlike the
// equihash set_target, this must NOT set sctx->is_equihash.
static bool kawpow_stratum_set_target(struct stratum_ctx *sctx, json_t *params)
{
	const char *tgt = json_string_value(json_array_get(params, 0));
	if (!tgt || strlen(tgt) != 64) {
		applog(LOG_ERR, "KawPoW set_target: invalid target");
		return false;
	}
	pthread_mutex_lock(&stratum_work_lock);
	hex2bin(sctx->job.kawpow_target, tgt, 32);
	// Reflect the new share target as the job difficulty (these pools don't send
	// a numeric mining.set_difficulty).
	sctx->job.diff = kawpow_target_to_diff(sctx->job.kawpow_target);
	sctx->next_diff = sctx->job.diff;
	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

// Pearl (PRL) mining.notify, object params: {header (76 bytes hex), height,
// job_id "<8hex>_<diff>", target (64 hex, big-endian), cert_version (optional)}.
static bool pearl_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	const char *job_id = json_string_value(json_object_get(params, "job_id"));
	const char *header = json_string_value(json_object_get(params, "header"));
	const char *target = json_string_value(json_object_get(params, "target"));
	json_t *j_height = json_object_get(params, "height");
	json_t *j_cert = json_object_get(params, "cert_version");
	int i;

	if (!json_is_object(params) || !job_id || !header || !target ||
	    strlen(header) != 152 || strlen(target) != 64 || strlen(job_id) > 100) {
		applog(LOG_ERR, "Pearl notify: invalid parameters");
		return false;
	}
	/* only certificate version 3 is implemented; a missing field means 3 */
	if (j_cert && !json_is_null(j_cert)) {
		json_int_t cv = json_is_integer(j_cert) ? json_integer_value(j_cert)
			: (json_is_string(j_cert) ? atoi(json_string_value(j_cert)) : -1);
		if (cv != 3) {
			static json_int_t warned = 0;
			if (cv != warned) {
				warned = cv;
				applog(LOG_ERR, "Pearl notify: pool requires certificate version %d, this miner "
					"supports only version 3; job refused (update the miner)", (int) cv);
			}
			/* replace the job so the miner idles instead of mining the old one */
			pthread_mutex_lock(&stratum_work_lock);
			free(sctx->job.job_id);
			sctx->job.job_id = strdup("pearl-refused");
			sctx->job.pearl_job = false;
			sctx->job.clean = true;
			pthread_mutex_unlock(&stratum_work_lock);
			return true;
		}
	}
	pthread_mutex_lock(&stratum_work_lock);
	if (!hex2bin(sctx->job.pearl_header, header, 76)) {
		pthread_mutex_unlock(&stratum_work_lock);
		applog(LOG_ERR, "Pearl notify: bad header hex");
		return false;
	}
	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);
	memcpy(sctx->job.pearl_target, target, 64);
	sctx->job.pearl_target[64] = '\0';
	memcpy(sctx->job.version, sctx->job.pearl_header, 4);
	memcpy(sctx->job.ntime, sctx->job.pearl_header + 68, 4);
	memcpy(sctx->job.nbits, sctx->job.pearl_header + 72, 4);
	for (i = 0; i < sctx->job.merkle_count; i++)
		free(sctx->job.merkle[i]);
	free(sctx->job.merkle);
	sctx->job.merkle = NULL;
	sctx->job.merkle_count = 0;
	sctx->job.height = j_height ? (uint32_t) json_integer_value(j_height) : 0;
	sctx->job.clean = true;
	sctx->job.pearl_job = true;
	/* the job id's suffix is the pool's difficulty band: display only */
	{
		const char *u = strrchr(job_id, '_');
		double d = u ? atof(u + 1) : 0.;
		sctx->job.diff = d > 0. ? d : 1.;
	}
	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

// Lumenite (MeshPool) mining.notify, with the finished header:
// [job_id, header_hex(160), nbits_hex, clean, extranonce2_hex, ntime_hex].
// The standard submit echoes this extranonce2.
static bool lumenite_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	const char *job_id = json_string_value(json_array_get(params, 0));
	const char *header = json_string_value(json_array_get(params, 1));
	const char *nbits  = json_string_value(json_array_get(params, 2));
	json_t *j_clean    = json_array_get(params, 3);
	const char *xn2    = json_string_value(json_array_get(params, 4));
	const char *stime  = json_string_value(json_array_get(params, 5));
	int i;

	if (!job_id || !header || !nbits || !xn2 || !stime ||
	    strlen(header) != 160 || strlen(nbits) != 8 || strlen(stime) != 8 ||
	    (strlen(xn2) & 1) || strlen(xn2) > 2 * sizeof(sctx->job.lmt_xnonce2)) {
		applog(LOG_ERR, "Lumenite notify: invalid parameters");
		return false;
	}

	pthread_mutex_lock(&stratum_work_lock);

	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);
	if (!hex2bin(sctx->job.lmt_header, header, 80) ||
	    !hex2bin(sctx->job.lmt_xnonce2, xn2, strlen(xn2) / 2)) {
		pthread_mutex_unlock(&stratum_work_lock);
		applog(LOG_ERR, "Lumenite notify: bad hex");
		return false;
	}
	sctx->job.lmt_xnonce2_len = strlen(xn2) / 2;
	hex2bin(sctx->job.nbits, nbits, 4);
	hex2bin(sctx->job.ntime, stime, 4);
	memcpy(sctx->job.version, sctx->job.lmt_header, 4);
	/* no merkle branch: drop any left from a standard job */
	for (i = 0; i < sctx->job.merkle_count; i++)
		free(sctx->job.merkle[i]);
	free(sctx->job.merkle);
	sctx->job.merkle = NULL;
	sctx->job.merkle_count = 0;
	sctx->job.height = 0;
	sctx->job.clean = j_clean ? json_is_true(j_clean) : true;
	sctx->job.lmt_job = true;
	sctx->job.diff = sctx->next_diff;

	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

static bool nebhash_json_u32(json_t *j, uint32_t *out)
{
	if (!j)
		return false;
	if (json_is_integer(j)) {
		const json_int_t v = json_integer_value(j);
		if (v < 0 || (uint64_t)v > UINT32_MAX)
			return false;
		*out = (uint32_t)v;
		return true;
	}
	if (json_is_string(j)) {
		const char *s = json_string_value(j);
		char *end = NULL;
		unsigned long long v = strtoull(s, &end, 0);
		if (end == s || *end || v > UINT32_MAX)
			return false;
		*out = (uint32_t) v;
		return true;
	}
	return false;
}

static bool nebhash_json_hex(json_t *j, unsigned char *out, size_t len)
{
	const char *s = j ? json_string_value(j) : NULL;
	return s && strlen(s) == 2 * len && hex2bin(out, s, len);
}

// neb-pool/1 mining.set_target: 32-byte little-endian pool target.
static bool nebhash_stratum_set_target(struct stratum_ctx *sctx, json_t *params)
{
	unsigned char target[32];
	if (!nebhash_json_hex(json_array_get(params, 0), target, 32)) {
		applog(LOG_ERR, "Nebhash set_target: invalid target");
		return false;
	}
	pthread_mutex_lock(&stratum_work_lock);
	memcpy(sctx->neb_pool_target, target, sizeof(target));
	sctx->neb_has_pool_target = true;
	/* Keep the active job's scan target in sync so the next generated work
	 * uses the new pool target (vardiff) without waiting for a notify. */
	memcpy(sctx->job.neb_scan_target, target, sizeof(target));
	sctx->job.diff = nebhash_target_to_diff(target);
	sctx->next_diff = sctx->job.diff;
	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

// neb-pool/1 mining.set_model: [slot, weights_hash, packed_weights]. The
// reference's model hash check is done in nebhash_set_model().
static bool nebhash_stratum_set_model(struct stratum_ctx *sctx, json_t *params)
{
	uint32_t slot;
	unsigned char hash[32];
	const char *w = json_string_value(json_array_get(params, 2));
	size_t packed_len;
	unsigned char *packed;
	int rc;

	(void) sctx;
	if (!nebhash_json_u32(json_array_get(params, 0), &slot) ||
	    !nebhash_json_hex(json_array_get(params, 1), hash, 32) ||
	    !w || (strlen(w) & 1)) {
		applog(LOG_ERR, "Nebhash set_model: invalid parameters");
		return false;
	}
	packed_len = strlen(w) / 2;
	if (!packed_len || packed_len > 65536) {
		applog(LOG_ERR, "Nebhash set_model: bad weights length %zu", packed_len);
		return false;
	}
	packed = (unsigned char*) malloc(packed_len);
	if (!packed || !hex2bin(packed, w, packed_len)) {
		free(packed);
		return false;
	}
	rc = nebhash_set_model((int) slot, hash, packed, packed_len);
	free(packed);
	if (rc) {
		applog(LOG_ERR, "Nebhash set_model: slot %u rejected (%d)", slot, rc);
		return false;
	}
	if (opt_debug)
		applog(LOG_DEBUG, "Nebhash model for slot %u accepted", slot);
	return true;
}

// neb-pool/1 mining.notify: one job object as the sole parameter.
static bool nebhash_stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	json_t *j = json_array_get(params, 0);
	const char *job_id;
	const char *cp, *cs;
	json_t *j_branch;
	size_t branch_count, i;
	unsigned char *branch = NULL;
	uint32_t version, time_start, bits, tx_count, slot, expiry, height, second_slot = 0;
	struct stratum_job *job = &sctx->job;
	unsigned char parent[32], target[32], share_target[32], shares_root[32], weights_hash[32];
	unsigned char second_weights_hash[32] = {};
	unsigned char cb_prefix[sizeof(job->neb_cb_prefix)], cb_suffix[sizeof(job->neb_cb_suffix)];

	if (!json_is_object(j)) {
		applog(LOG_ERR, "Nebhash notify: expected a job object");
		return false;
	}
	job_id = json_string_value(json_object_get(j, "job_id"));
	cp = json_string_value(json_object_get(j, "coinbase_prefix"));
	cs = json_string_value(json_object_get(j, "coinbase_suffix"));
	const size_t prefix_len = cp ? strlen(cp) : 0;
	const size_t suffix_len = cs ? strlen(cs) : 0;
	j_branch = json_object_get(j, "branch");
	branch_count = json_array_size(j_branch);

	json_t *slots = json_object_get(j, "slots");
	json_t *hashes = json_object_get(j, "weights_hashes");
	const bool combined = slots || hashes;
	if (!nebhash_json_u32(json_object_get(j, "height"), &height) ||
	    (height >= 30420 && !combined)) {
		applog(LOG_ERR, "Nebhash notify: missing height or combined models");
		return false;
	}
	if (combined) {
		if (json_array_size(slots) != 2 || json_array_size(hashes) != 2 ||
		    !nebhash_json_u32(json_array_get(slots, 0), &slot) ||
		    !nebhash_json_u32(json_array_get(slots, 1), &second_slot) ||
		    !nebhash_json_hex(json_array_get(hashes, 0), weights_hash, sizeof(weights_hash)) ||
		    !nebhash_json_hex(json_array_get(hashes, 1), second_weights_hash, sizeof(second_weights_hash))) {
			applog(LOG_ERR, "Nebhash notify: expected two combined models");
			return false;
		}
	} else if (!nebhash_json_u32(json_object_get(j, "slot"), &slot) ||
	           !nebhash_json_hex(json_object_get(j, "weights_hash"), weights_hash, sizeof(weights_hash))) {
		applog(LOG_ERR, "Nebhash notify: invalid legacy model");
		return false;
	}

	/* job->job_id is a heap pointer here, not the fixed work->job_id buffer. */
	if (!job_id || !*job_id || strlen(job_id) >= 64 ||
	    !cp || (prefix_len & 1) || prefix_len / 2 > sizeof(cb_prefix) ||
	    !cs || (suffix_len & 1) || suffix_len / 2 > sizeof(cb_suffix) ||
	    !hex2bin(cb_prefix, cp, prefix_len / 2) ||
	    !hex2bin(cb_suffix, cs, suffix_len / 2) ||
	    branch_count > 4096 ||
	    !nebhash_json_u32(json_object_get(j, "version"), &version) ||
	    !nebhash_json_u32(json_object_get(j, "time_start"), &time_start) ||
	    !nebhash_json_u32(json_object_get(j, "bits"), &bits) ||
	    !nebhash_json_u32(json_object_get(j, "tx_count"), &tx_count) ||
	    slot >= 16 || second_slot >= 16 ||
	    !nebhash_json_u32(json_object_get(j, "expiry"), &expiry) ||
	    !nebhash_json_hex(json_object_get(j, "parent"), parent, sizeof(parent)) ||
	    !nebhash_json_hex(json_object_get(j, "target"), target, sizeof(target)) ||
	    !nebhash_json_hex(json_object_get(j, "share_target"), share_target, sizeof(share_target)) ||
	    !nebhash_json_hex(json_object_get(j, "shares_root"), shares_root, sizeof(shares_root))) {
		applog(LOG_ERR, "Nebhash notify: invalid job fields");
		return false;
	}
	if (branch_count) {
		branch = (unsigned char*) malloc(branch_count * 32);
		if (!branch) {
			applog(LOG_ERR, "Nebhash notify: cannot allocate %zu branch entries", branch_count);
			return false;
		}
	}
	for (i = 0; i < branch_count; i++) {
		if (!nebhash_json_hex(json_array_get(j_branch, i), branch + i * 32, 32)) {
			applog(LOG_ERR, "Nebhash notify: invalid merkle branch %zu", i);
			free(branch);
			return false;
		}
	}
	if (sctx->xnonce2_size > (int)sizeof(job->neb_xnonce2)) {
		applog(LOG_ERR, "Nebhash notify: extranonce2 size %zu too large", sctx->xnonce2_size);
		free(branch);
		return false;
	}

	char *new_job_id = strdup(job_id);
	if (!new_job_id) {
		free(branch);
		applog(LOG_ERR, "Nebhash notify: cannot allocate job ID");
		return false;
	}

	pthread_mutex_lock(&stratum_work_lock);
	free(job->job_id);
	job->job_id = new_job_id;
	job->neb_version = version;
	job->neb_time_start = time_start;
	job->neb_bits = bits;
	job->neb_tx_count = tx_count;
	job->neb_slot = (uint8_t) slot;
	job->neb_second_slot = (uint8_t)second_slot;
	job->neb_combined = combined;
	memcpy(job->neb_second_weights_hash, second_weights_hash, sizeof(second_weights_hash));
	job->neb_expiry = expiry;
	job->neb_cb_prefix_len = prefix_len / 2;
	job->neb_cb_suffix_len = suffix_len / 2;
	memcpy(job->neb_cb_prefix, cb_prefix, job->neb_cb_prefix_len);
	memcpy(job->neb_cb_suffix, cb_suffix, job->neb_cb_suffix_len);
	memcpy(job->neb_parent, parent, sizeof(parent));
	memcpy(job->neb_target, target, sizeof(target));
	memcpy(job->neb_share_target, share_target, sizeof(share_target));
	memcpy(job->neb_shares_root, shares_root, sizeof(shares_root));
	memcpy(job->neb_weights_hash, weights_hash, sizeof(weights_hash));
	free(job->neb_branch);
	job->neb_branch = branch;
	job->neb_branch_count = branch_count;
	memcpy(job->neb_scan_target,
		sctx->neb_has_pool_target ? sctx->neb_pool_target : job->neb_share_target,
		sizeof(job->neb_scan_target));
	/* extranonce2 keeps rolling for the whole session; it is zeroed only with
	 * the job at session start (stratum_free_job). Resetting it per notify
	 * rebuilt an already-mined header whenever a pool re-sent the same job
	 * (meshpool does, with clean=true), so the scan re-found the shares it had
	 * submitted ~20 s earlier: duplicates. */
	/* NEB work protocol: a share is reportable only on the job's reference
	 * header (zero extranonce, time_start), and every job has a new one */
	if (!job->xnonce2 || nebw_on)
		memset(job->neb_xnonce2, 0, sizeof(job->neb_xnonce2));
	job->xnonce2 = job->neb_xnonce2;
	job->height = height;
	job->clean = json_object_get(j, "clean") ? json_is_true(json_object_get(j, "clean")) : true;
	job->diff = nebhash_target_to_diff(job->neb_scan_target);
	job->is_nebhash = true;
	pthread_mutex_unlock(&stratum_work_lock);
	return true;
}

static bool stratum_notify(struct stratum_ctx *sctx, json_t *params)
{
	const char *job_id, *prevhash, *coinb1, *coinb2, *version, *nbits, *stime;
	const char *claim = NULL, *nreward = NULL;
	size_t coinb1_size, coinb2_size;
	bool clean, ret = false;
	int merkle_count, i, p=0;
	json_t *merkle_arr;
	uchar **merkle = NULL;
	// uchar(*merkle_tree)[32] = { 0 };
	int ntime;
	char algo[64] = { 0 };
	get_currentalgo(algo, sizeof(algo));
	bool has_claim = !strcasecmp(algo, "lbry");
	/* EqPay sends its two EVM state roots as a tenth parameter, in the slot lbry
	 * uses for its claim. Gated on the parameter count as well as the algo: a
	 * pool that omits them must fail loudly below rather than shift every
	 * following field by one. */
	const char *eqpay_roots = NULL;
	bool has_eqpay_roots = (opt_algo == ALGO_YESPOWEREQPAY)
	                       && (json_array_size(params) == 10);

	if (opt_algo == ALGO_HOOSAT)
		return hoosat_stratum_notify(sctx, params);
	// KawPoW-family pools push mining.set_target (which otherwise flips
	// is_equihash), so route their notify before the is_equihash branch.
	if (opt_algo == ALGO_XHASH) {
		/* Two dialects:
		 *  - KawPoW-style 7 params [job, header, seed, target, clean,
		 *    height, nbits] — param 3 is the target string.
		 *  - EthereumStratum [job, seed, header, clean, height?] — param 3
		 *    is a boolean "clean" flag (rplant adds a 5th height param).
		 * Detect by the type of param 3, not the count. */
		if (json_is_string(json_array_get(params, 3)))
			return kawpow_stratum_notify(sctx, params);
		return xhash_stratum_notify(sctx, params);
	}
	if (is_progpow_algo(opt_algo)) {
		return kawpow_stratum_notify(sctx, params);
	}
	if (opt_algo == ALGO_NEBHASH)
		return nebhash_stratum_notify(sctx, params);
	if (opt_algo == ALGO_PEARLHASH)
		return pearl_stratum_notify(sctx, params);
	/* Set-only in kawpow_stratum_notify(): reaching here means this job is not a
	 * ProgPoW one, so the flag must not outlive the algo that set it. */
	sctx->job.is_kawpow = false;

	/* Verus uses the equihash stratum dialect */
	if (opt_algo == ALGO_VERUS)
		sctx->is_equihash = true;
	if (sctx->is_equihash) {
		return equi_stratum_notify(sctx, params);
	}

	if (opt_algo == ALGO_SHA256DV) {
		return sha256dv_stratum_notify(sctx, params);
	}

	if (opt_algo == ALGO_HOMESCRYPT && json_array_size(params) == 6)
		return lumenite_stratum_notify(sctx, params);

	job_id = json_string_value(json_array_get(params, p++));
	prevhash = json_string_value(json_array_get(params, p++));
	if (has_claim) {
		claim = json_string_value(json_array_get(params, p++));
		if (!claim || strlen(claim) != 64) {
			applog(LOG_ERR, "Stratum notify: invalid claim parameter");
			goto out;
		}
	}
	if (has_eqpay_roots) {
		eqpay_roots = json_string_value(json_array_get(params, p++));
		if (!eqpay_roots || strlen(eqpay_roots) < 128) {
			applog(LOG_ERR, "Stratum notify: invalid EqPay state root parameter");
			goto out;
		}
	} else if (opt_algo == ALGO_YESPOWEREQPAY) {
		/* Consensus data, so there is no safe default: mining without it produces
		 * a well-formed digest that the pool rejects 100% of the time, with no
		 * local symptom. Refuse the job instead of inventing roots. */
		applog(LOG_ERR, "Stratum notify: EqPay job carries no state roots (%d params)",
		       (int) json_array_size(params));
		goto out;
	}
	coinb1 = json_string_value(json_array_get(params, p++));
	coinb2 = json_string_value(json_array_get(params, p++));
	merkle_arr = json_array_get(params, p++);
	if (!merkle_arr || !json_is_array(merkle_arr))
		goto out;
	merkle_count = (int) json_array_size(merkle_arr);
	version = json_string_value(json_array_get(params, p++));
	nbits = json_string_value(json_array_get(params, p++));
	stime = json_string_value(json_array_get(params, p++));
	clean = json_is_true(json_array_get(params, p)); p++;
	nreward = json_string_value(json_array_get(params, p++));

	if (!job_id || !prevhash || !coinb1 || !coinb2 || !version || !nbits || !stime ||
	    strlen(prevhash) != 64 || strlen(version) != 8 ||
	    strlen(nbits) != 8 || strlen(stime) != 8) {
		applog(LOG_ERR, "Stratum notify: invalid parameters");
		goto out;
	}

	/* store stratum server time diff */
	hex2bin((uchar *)&ntime, stime, 4);
	ntime = swab32(ntime) - (uint32_t) time(0);
	if (ntime > sctx->srvtime_diff) {
		sctx->srvtime_diff = ntime;
		if (opt_protocol && ntime > 20)
			applog(LOG_DEBUG, "stratum time is at least %ds in the future", ntime);
	}

	if (merkle_count)
		merkle = (uchar**) malloc(merkle_count * sizeof(char *));
	for (i = 0; i < merkle_count; i++) {
		const char *s = json_string_value(json_array_get(merkle_arr, i));
		if (!s || strlen(s) != 64) {
			while (i--)
				free(merkle[i]);
			free(merkle);
			applog(LOG_ERR, "Stratum notify: invalid Merkle branch");
			goto out;
		}
		merkle[i] = (uchar*) malloc(32);
		hex2bin(merkle[i], s, 32);
	}

	pthread_mutex_lock(&stratum_work_lock);

	coinb1_size = strlen(coinb1) / 2;
	coinb2_size = strlen(coinb2) / 2;
	sctx->job.coinbase_size = coinb1_size + sctx->xnonce1_size +
	                          sctx->xnonce2_size + coinb2_size;

	sctx->job.coinbase = (uchar*) realloc(sctx->job.coinbase, sctx->job.coinbase_size);
	sctx->job.xnonce2 = sctx->job.coinbase + coinb1_size + sctx->xnonce1_size;
	hex2bin(sctx->job.coinbase, coinb1, coinb1_size);
	memcpy(sctx->job.coinbase + coinb1_size, sctx->xnonce1, sctx->xnonce1_size);

	if (!sctx->job.job_id || strcmp(sctx->job.job_id, job_id))
		memset(sctx->job.xnonce2, 0, sctx->xnonce2_size);
	hex2bin(sctx->job.xnonce2 + sctx->xnonce2_size, coinb2, coinb2_size);

	free(sctx->job.job_id);
	sctx->job.job_id = strdup(job_id);
	hex2bin(sctx->job.prevhash, prevhash, 32);
	if (has_claim) hex2bin(sctx->job.claim, claim, 32);
	sctx->job.has_eqpay_roots = has_eqpay_roots;
	if (has_eqpay_roots) hex2bin(sctx->job.eqpay_roots, eqpay_roots, 64);

	sctx->job.height = getblocheight(sctx);

	for (i = 0; i < sctx->job.merkle_count; i++)
		free(sctx->job.merkle[i]);
	free(sctx->job.merkle);
	sctx->job.merkle = merkle;
	sctx->job.merkle_count = merkle_count;

	hex2bin(sctx->job.version, version, 4);
	hex2bin(sctx->job.nbits, nbits, 4);
	hex2bin(sctx->job.ntime, stime, 4);
	if(nreward != NULL)
	{
		if(strlen(nreward) == 4)
			hex2bin(sctx->job.nreward, nreward, 2);
	}
	sctx->job.clean = clean;
	sctx->job.lmt_job = false;

	sctx->job.diff = sctx->next_diff;

	pthread_mutex_unlock(&stratum_work_lock);

	ret = true;

out:
	return ret;
}

extern volatile time_t g_work_time;
static bool stratum_set_difficulty(struct stratum_ctx *sctx, json_t *params)
{
	double diff;

	diff = json_number_value(json_array_get(params, 0));
	if (diff <= 0.0)
		return false;

	pthread_mutex_lock(&stratum_work_lock);
	sctx->next_diff = diff;
	if (opt_algo == ALGO_XHASH) {
		/* EthereumStratum pools send a numeric difficulty; derive the
		 * 256-bit share boundary used by the scanhash kernel. */
		xhash_diff_to_target(sctx->job.kawpow_target, diff);
	}
	pthread_mutex_unlock(&stratum_work_lock);

	return true;
}

static bool stratum_reconnect(struct stratum_ctx *sctx, json_t *params)
{
	json_t *port_val;
	const char *host, *sep;
	char *url;
	int port;

	host = json_string_value(json_array_get(params, 0));
	port_val = json_array_get(params, 1);
	if (json_is_string(port_val))
		port = atoi(json_string_value(port_val));
	else
		port = (int) json_integer_value(port_val);
	if (!host || !port)
		return false;

	/* Keep the original transport scheme: an SSL pool must not be downgraded
	 * to plaintext when it asks us to reconnect to another host/port. */
	sep = sctx->url ? strstr(sctx->url, "://") : NULL;
	url = (char*)malloc((sep ? (size_t)(sep - sctx->url) + 3 : 14) + strlen(host) + 16);
	if (sep) {
		memcpy(url, sctx->url, (size_t)(sep - sctx->url) + 3);
		sprintf(url + (sep - sctx->url) + 3, "%s:%d", host, port);
	} else
		sprintf(url, "stratum+tcp://%s:%d", host, port);

	applog(LOG_NOTICE, "Server requested reconnection to %s", url);

	free(sctx->url);
	sctx->url = url;
	stratum_disconnect(sctx);

	return true;
}

static bool stratum_pong(struct stratum_ctx *sctx, json_t *id)
{
	char buf[64];
	bool ret = false;

	if (!id || json_is_null(id))
		return ret;

	sprintf(buf, "{\"id\":%d,\"result\":\"pong\",\"error\":null}",
		(int) json_integer_value(id));
	ret = stratum_send_line(sctx, buf);

	return ret;
}

static bool stratum_get_algo(struct stratum_ctx *sctx, json_t *id, json_t *params)
{
	char algo[64] = { 0 };
	char *s;
	json_t *val;
	bool ret = true;

	if (!id || json_is_null(id))
		return false;

	get_currentalgo(algo, sizeof(algo));

	val = json_object();
	json_object_set(val, "id", id);
	json_object_set_new(val, "error", json_null());
	json_object_set_new(val, "result", json_string(algo));

	s = json_dumps(val, 0);
	ret = stratum_send_line(sctx, s);
	json_decref(val);
	free(s);

	return ret;
}

#include "core/gpu/nvml.h"
extern char driver_version[32];
extern int cuda_arch[MAX_GPUS];

void gpu_increment_reject(int thr_id)
{
	struct cgpu_info *gpu = &thr_info[thr_id].gpu;
	if (gpu) gpu->rejected++;
}

static bool json_object_set_error(json_t *result, int code, const char *msg)
{
	json_t *val = json_object();
	json_object_set_new(val, "code", json_integer(code));
	json_object_set_new(val, "message", json_string(msg));
	return json_object_set_new(result, "error", val) != -1;
}

/* allow to report algo/device perf to the pool for algo stats */
static bool stratum_benchdata(json_t *result, json_t *params, int thr_id)
{
	char algo[64] = { 0 };
	char vid[32], arch[8], driver[32];
	char *card;
	char os[8];
	uint32_t watts = 0, plimit = 0;
	int dev_id = device_map[thr_id];
	int cuda_ver = cuda_version();
	struct cgpu_info *cgpu = &thr_info[thr_id].gpu;
	json_t *val;

	if (!cgpu || !opt_stratum_stats) return false;

#if defined(WIN32) && (defined(_M_X64) || defined(__x86_64__))
	strcpy(os, "win64");
#else
	strcpy(os, is_windows() ? "win32" : "linux");
#endif

	cuda_gpu_info(cgpu);
#ifdef USE_WRAPNVML
	cgpu->has_monitoring = true;
	if (cgpu->monitor.gpu_power)
		cgpu->gpu_power = cgpu->monitor.gpu_power;
	else
		cgpu->gpu_power = gpu_power(cgpu); // mWatts
	watts = (cgpu->gpu_power >= 1000) ? cgpu->gpu_power / 1000 : 0; // ignore nvapi %
	plimit = device_plimit[dev_id] > 0 ? device_plimit[dev_id] : 0;
	gpu_info(cgpu); // vid/pid
#endif
	get_currentalgo(algo, sizeof(algo));

	card = device_name[dev_id];
	cgpu->khashes = stats_get_speed(thr_id, 0.0) / 1000.0;

	sprintf(vid, "%04hx:%04hx", cgpu->gpu_vid, cgpu->gpu_pid);
	sprintf(arch, "%d", (int) cgpu->gpu_arch);
	if (cuda_arch[dev_id] > 0 && cuda_arch[dev_id] != cgpu->gpu_arch) {
		// if binary was not compiled for the highest cuda arch, add it
		snprintf(arch, 8, "%d@%d", (int) cgpu->gpu_arch, cuda_arch[dev_id]);
	}
	snprintf(driver, 32, "CUDA %d.%d %s", cuda_ver/1000, (cuda_ver%1000) / 10, driver_version);
	driver[31] = '\0';

	val = json_object();
	json_object_set_new(val, "algo", json_string(algo));
	json_object_set_new(val, "type", json_string("gpu"));
	json_object_set_new(val, "device", json_string(card));
	json_object_set_new(val, "vendorid", json_string(vid));
	json_object_set_new(val, "arch", json_string(arch));
	json_object_set_new(val, "freq", json_integer(cgpu->gpu_clock/1000));
	json_object_set_new(val, "memf", json_integer(cgpu->gpu_memclock/1000));
	json_object_set_new(val, "curr_freq", json_integer(cgpu->monitor.gpu_clock));
	json_object_set_new(val, "curr_memf", json_integer(cgpu->monitor.gpu_memclock));
	json_object_set_new(val, "power", json_integer(watts));
	json_object_set_new(val, "plimit", json_integer(plimit));
	json_object_set_new(val, "khashes", json_real(cgpu->khashes));
	json_object_set_new(val, "intensity", json_real(cgpu->intensity));
	json_object_set_new(val, "throughput", json_integer(cgpu->throughput));
	json_object_set_new(val, "client", json_string(PACKAGE_NAME "/" PACKAGE_VERSION));
	json_object_set_new(val, "os", json_string(os));
	json_object_set_new(val, "driver", json_string(driver));

	json_object_set_new(result, "result", val);

	return true;
}

static bool stratum_get_stats(struct stratum_ctx *sctx, json_t *id, json_t *params)
{
	char *s;
	json_t *val;
	bool ret;

	if (!id || json_is_null(id))
		return false;

	val = json_object();
	json_object_set(val, "id", id);

	ret = stratum_benchdata(val, params, 0);

	if (!ret) {
		json_object_set_error(val, 1, "disabled"); //EPERM
	} else {
		json_object_set_new(val, "error", json_null());
	}

	s = json_dumps(val, 0);
	ret = stratum_send_line(sctx, s);
	json_decref(val);
	free(s);

	return ret;
}

static bool stratum_get_version(struct stratum_ctx *sctx, json_t *id, json_t *params)
{
	char *s;
	json_t *val;
	bool ret = true;

	if (!id || json_is_null(id))
		return false;

	val = json_object();
	json_object_set(val, "id", id);
	json_object_set_new(val, "result", json_string(USER_AGENT));
	if (ret) json_object_set_new(val, "error", json_null());

	s = json_dumps(val, 0);
	ret = stratum_send_line(sctx, s);

	json_decref(val);
	free(s);

	return ret;
}

static bool stratum_show_message(struct stratum_ctx *sctx, json_t *id, json_t *params)
{
	char *s;
	json_t *val;
	bool ret;

	if (sctx->is_equihash)
		return equi_stratum_show_message(sctx, id, params);

	val = json_array_get(params, 0);
	if (val)
		applog(LOG_NOTICE, "MESSAGE FROM SERVER: %s", json_string_value(val));
	
	if (!id || json_is_null(id))
		return true;

	val = json_object();
	json_object_set(val, "id", id);
	json_object_set_new(val, "error", json_null());
	json_object_set_new(val, "result", json_true());
	s = json_dumps(val, 0);
	ret = stratum_send_line(sctx, s);
	json_decref(val);
	free(s);

	return ret;
}

static bool stratum_unknown_method(struct stratum_ctx *sctx, json_t *id)
{
	char *s;
	json_t *val;
	bool ret = false;

	/* An unknown notification (null id) needs no answer: report it handled.
	 * Returning false here made stratum_authorize() take it for the authorize
	 * answer (meshpool sends mining.nodes in that window) and fail the login;
	 * the main loop's fallback, stratum_handle_response(), ignores null ids. */
	if (!id || json_is_null(id))
		return true;

	val = json_object();
	json_object_set(val, "id", id);
	json_object_set_new(val, "result", json_false());
	json_object_set_error(val, 38, "unknown method"); // ENOSYS

	s = json_dumps(val, 0);
	ret = stratum_send_line(sctx, s);
	json_decref(val);
	free(s);

	return ret;
}

static void nebhash_json_scalar(json_t *j, char *out, size_t len)
{
	out[0] = '\0';
	if (!j)
		return;
	if (json_is_string(j))
		snprintf(out, len, "%s", json_string_value(j));
	else if (json_is_integer(j))
		snprintf(out, len, "%" PRId64, json_integer_value(j));
}

// neb-pool/1 extension: only sent after the node accepted a block candidate.
// mining.submit is answered earlier, so this is the first reliable solve.
// Yiimp sends an object {job_id, extranonce2, ntime, nonce, blockhash, height};
// the positional [job_id, nonce?, blockhash?] form is kept for older pools.
static bool nebhash_stratum_block(struct stratum_ctx *sctx, json_t *params)
{
	json_t *obj = NULL, *arr = NULL;
	char job[96], nonce[96], hash[96];

	if (params) {
		if (json_typeof(params) == JSON_OBJECT)
			obj = params;
		else if (json_typeof(params) == JSON_ARRAY)
			arr = params;
	}
	if (!obj && !arr)
		return false;

	nebhash_json_scalar(obj ? json_object_get(obj, "job_id") : json_array_get(arr, 0),
	                    job, sizeof(job));
	nebhash_json_scalar(obj ? json_object_get(obj, "nonce") : json_array_get(arr, 1),
	                    nonce, sizeof(nonce));
	nebhash_json_scalar(obj ? json_object_get(obj, "blockhash") : json_array_get(arr, 2),
	                    hash, sizeof(hash));

	if (!job[0] && !hash[0])
		return false;

	stratum_block_accepted(sctx, job, nonce, hash);
	return true;
}

bool stratum_handle_method(struct stratum_ctx *sctx, const char *s)
{
	json_t *val, *id, *params;
	json_error_t err;
	const char *method;
	bool ret = false;
	char *quoted = NULL;

	/* htn-stratum-bridge sends the pre-PoW hash as four u64 JSON numbers, which our
	 * jansson rejects above 2^63: quote them first, exactly. */
	if (opt_algo == ALGO_HOOSAT) {
		quoted = hoosat_quote_big_ints(s);
		if (!quoted) return false;
		s = quoted;
	}

	val = JSON_LOADS(s, &err);
	if (!val) {
		applog(LOG_ERR, "JSON decode failed(%d): %s", err.line, err.text);
		goto out;
	}

	id = json_object_get(val, "id");
	method = json_string_value(json_object_get(val, "method"));
	if (opt_algo == ALGO_PROGPOWZ) {
		json_t *result = json_object_get(val, "result");
		if ((!method && json_is_array(result)) || (method && !strcasecmp(method, "mining.notify"))) {
			params = json_is_array(result) ? result : json_object_get(val, "params");
			// mining.notify params include a leading job ID; EthProxy results do not.
			const size_t offset = !json_is_array(result) && json_array_size(params) == 5 ? 1 : 0;
			if (!progpowz_stratum_work(sctx, params, offset))
				applog(LOG_WARNING, "ProgPoWZ: invalid EthProxy job (expected header, seed, target and height)");
			ret = true;
			goto out;
		}
	}
	if (!method)
		goto out;
	params = json_object_get(val, "params");

	if (!strcasecmp(method, "mining.notify")) {
		ret = stratum_notify(sctx, params);
		goto out;
	}
	if (!strcasecmp(method, "mining.ping")) { // cgminer 4.7.1+
		if (opt_debug) applog(LOG_DEBUG, "Pool ping");
		ret = stratum_pong(sctx, id);
		goto out;
	}
	if (!strcasecmp(method, "mining.set_difficulty")) {
		ret = stratum_set_difficulty(sctx, params);
		goto out;
	}
	if (!strcasecmp(method, "mining.set_target")) {
		if (opt_algo == ALGO_NEBHASH) {
			ret = nebhash_stratum_set_target(sctx, params);
			goto out;
		}
		if (is_progpow_algo(opt_algo)) {
			ret = kawpow_stratum_set_target(sctx, params);
			goto out;
		}
		sctx->is_equihash = true;
		ret = equi_stratum_set_target(sctx, params);
		goto out;
	}
	if (!strcasecmp(method, "mining.set_model")) {
		if (opt_algo == ALGO_NEBHASH) {
			ret = nebhash_stratum_set_model(sctx, params);
			goto out;
		}
	}
	if (!strcasecmp(method, "mining.block")) {
		if (opt_algo == ALGO_NEBHASH) {
			ret = nebhash_stratum_block(sctx, params);
			goto out;
		}
	}
	// The Hoosat bridge can send this without the "mining." prefix.
	if (opt_algo == ALGO_HOOSAT &&
	    (!strcasecmp(method, "set_extranonce") || !strcasecmp(method, "mining.set_extranonce"))) {
		ret = hoosat_set_extranonce(sctx, params);
		goto out;
	}
	if (!strcasecmp(method, "mining.set_extranonce")) {
		ret = stratum_parse_extranonce(sctx, params, 0);
		goto out;
	}
	if (!strcasecmp(method, "client.reconnect")) {
		ret = stratum_reconnect(sctx, params);
		goto out;
	}
	if (!strcasecmp(method, "client.get_algo")) { // ccminer only yet!
		// will prevent wrong algo parameters on a pool, will be used as test on rejects
		if (!opt_quiet) applog(LOG_NOTICE, "Pool asked your algo parameter");
		ret = stratum_get_algo(sctx, id, params);
		goto out;
	}
	if (!strcasecmp(method, "client.get_stats")) { // ccminer/yiimp only yet!
		// optional to fill device benchmarks
		ret = stratum_get_stats(sctx, id, params);
		goto out;
	}
	if (!strcasecmp(method, "client.get_version")) { // common
		ret = stratum_get_version(sctx, id, params);
		goto out;
	}
	if (!strcasecmp(method, "client.show_message")) { // common
		ret = stratum_show_message(sctx, id, params);
		goto out;
	}
	if (sctx->rpc2 && !strcasecmp(method, "job")) { // xmr/bbr
		ret = rpc2_stratum_job(sctx, id, params);
		goto out;
	}

	if (!ret) {
		// don't fail = disconnect stratum on unknown (and optional?) methods
		if (opt_debug) applog(LOG_WARNING, "unknown stratum method %s!", method);
		ret = stratum_unknown_method(sctx, id);
	}

out:
	if (val)
		json_decref(val);
	free(quoted);

	return ret;
}

struct thread_q *tq_new(void)
{
	struct thread_q *tq;

	tq = (struct thread_q *)calloc(1, sizeof(*tq));
	if (!tq)
		return NULL;

	INIT_LIST_HEAD(&tq->q);
	pthread_mutex_init(&tq->mutex, NULL);
	pthread_cond_init(&tq->cond, NULL);

	return tq;
}

void tq_free(struct thread_q *tq)
{
	struct tq_ent *ent, *iter;

	if (!tq)
		return;

	list_for_each_entry_safe(ent, iter, &tq->q, q_node, struct tq_ent, struct tq_ent) {
		list_del(&ent->q_node);
		free(ent);
	}

	pthread_cond_destroy(&tq->cond);
	pthread_mutex_destroy(&tq->mutex);

	memset(tq, 0, sizeof(*tq));	/* poison */
	free(tq);
}

static void tq_freezethaw(struct thread_q *tq, bool frozen)
{
	pthread_mutex_lock(&tq->mutex);

	tq->frozen = frozen;

	pthread_cond_signal(&tq->cond);
	pthread_mutex_unlock(&tq->mutex);
}

void tq_freeze(struct thread_q *tq)
{
	tq_freezethaw(tq, true);
}

void tq_thaw(struct thread_q *tq)
{
	tq_freezethaw(tq, false);
}

bool tq_push(struct thread_q *tq, void *data)
{
	struct tq_ent *ent;
	bool rc = true;

	ent = (struct tq_ent *)calloc(1, sizeof(*ent));
	if (!ent)
		return false;

	ent->data = data;
	INIT_LIST_HEAD(&ent->q_node);

	pthread_mutex_lock(&tq->mutex);

	if (!tq->frozen) {
		list_add_tail(&ent->q_node, &tq->q);
	} else {
		free(ent);
		rc = false;
	}

	pthread_cond_signal(&tq->cond);
	pthread_mutex_unlock(&tq->mutex);

	return rc;
}

void *tq_pop(struct thread_q *tq, const struct timespec *abstime)
{
	struct tq_ent *ent;
	void *rval = NULL;
	int rc;

	pthread_mutex_lock(&tq->mutex);

	if (!list_empty(&tq->q))
		goto pop;

	if (abstime)
		rc = pthread_cond_timedwait(&tq->cond, &tq->mutex, abstime);
	else
		rc = pthread_cond_wait(&tq->cond, &tq->mutex);
	if (rc)
		goto out;
	if (list_empty(&tq->q))
		goto out;

pop:
	ent = list_entry(tq->q.next, struct tq_ent, q_node);
	rval = ent->data;

	list_del(&ent->q_node);
	free(ent);

out:
	pthread_mutex_unlock(&tq->mutex);
	return rval;
}

/**
 * @param buf char[9] mini
 * @param time_t timer to convert
 */
size_t time2str(char* buf, time_t timer)
{
	struct tm* tm_info;
	tm_info = localtime(&timer);
	return strftime(buf, 19, "%H:%M:%S", tm_info);
}

/**
 * Alloc and returns time string (to be freed)
 * @param time_t timer to convert
 */
char* atime2str(time_t timer)
{
	char* buf = (char*) malloc(16);
	memset(buf, 0, 16);
	time2str(buf, timer);
	return buf;
}

/* sprintf can be used in applog */
static char* format_hash(char* buf, uint8_t* h)
{
	uchar *hash = (uchar*) h;
	int len = 0;
	for (int i=0; i < 32; i += 4) {
		len += sprintf(buf+len, "%02x%02x%02x%02x ",
			hash[i], hash[i+1], hash[i+2], hash[i+3]);
	}
	return buf;
}

/* to debug diff in data */
void applog_compare_hash(void *hash, void *hash_ref)
{
	char s[256] = "";
	int len = 0;
	uchar* hash1 = (uchar*)hash;
	uchar* hash2 = (uchar*)hash_ref;
	for (int i=0; i < 32; i += 4) {
		const char *color = memcmp(hash1+i, hash2+i, 4) ? CL_WHT : CL_GRY;
		len += sprintf(s+len, "%s%02x%02x%02x%02x " CL_GRY, color,
			hash1[i], hash1[i+1], hash1[i+2], hash1[i+3]);
		s[len] = '\0';
	}
	applog(LOG_DEBUG, "%s", s);
}

void applog_hash(void *hash)
{
	char s[128] = {'\0'};
	applog(LOG_DEBUG, "%s", format_hash(s, (uint8_t*)hash));
}

void applog_hash64(void *hash)
{
	char s[128] = {'\0'};
	char t[128] = {'\0'};
	applog(LOG_DEBUG, "%s %s", format_hash(s, (uint8_t*)hash), format_hash(t, &((uint8_t*)hash)[32]));
}

void applog_hex(void *data, int len)
{
	char* hex = bin2hex((uchar*)data, len);
	applog(LOG_DEBUG, "%s", hex);
	free(hex);
}

#define printpfx(n,h) \
	printf("%s%11s%s: %s\n", CL_GRN, n, CL_N, format_hash(s, h))

static uint32_t zrtest[20] = {
	swab32(0x01806486),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x00000000),
	swab32(0x2ab03251),
	swab32(0x87d4f28b),
	swab32(0x6e22f086),
	swab32(0x4845ddd5),
	swab32(0x0ac4e6aa),
	swab32(0x22a1709f),
	swab32(0xfb4275d9),
	swab32(0x25f26636),
	swab32(0x300eed54),
	swab32(0xffff0f1e),
	swab32(0x2a9e2300),
};

void do_gpu_tests(void)
{
#ifdef _DEBUG
	unsigned long done;
	char s[128] = { '\0' };
	struct work work;
	memset(&work, 0, sizeof(work));

	opt_tracegpu = true;
	work_restart = (struct work_restart*) malloc(sizeof(struct work_restart));
	work_restart[0].restart = 1;
	work.target[7] = 0xffff;

	//struct timeval tv;
	//memset(work.data, 0, sizeof(work.data));
	//scanhash_scrypt_jane(0, &work, NULL, 1, &done, &tv, &tv);

	memset(work.data, 0, sizeof(work.data));
	work.data[0] = 0;
	scanhash_hmq1725(0, &work, 1, &done);

	free(work_restart);
	work_restart = NULL;
	opt_tracegpu = false;
#endif
}

void print_hash_tests(void)
{
	uchar *scratchbuf = NULL;
	char s[128] = {'\0'};
	uchar hash[128];
	uchar buf[192];

	// work space for scratchpad based algos
	scratchbuf = (uchar*)calloc(128, 1024);
	memset(buf, 0, sizeof buf);

	// buf[0] = 1; buf[64] = 2; // for endian tests

	printf(CL_WHT "CPU HASH ON EMPTY BUFFER RESULTS:" CL_N "\n");

	allium_hash(&hash[0], &buf[0]);
	printpfx("allium", hash);

	heavyhash_hash(&hash[0], &buf[0]);
	printpfx("heavyhash", hash);

	bastionhash(&hash[0], &buf[0]);
	printpfx("bastion", hash);

	blake256hash(&hash[0], &buf[0], 8);
	printpfx("blakecoin", hash);

	blake256hash(&hash[0], &buf[0], 14);
	printpfx("blake", hash);

	blake2s_hash(&hash[0], &buf[0]);
	printpfx("blake2s", hash);

	bmw_hash(&hash[0], &buf[0]);
	printpfx("bmw", hash);

	bmw512_hash(&hash[0], &buf[0]);
	printpfx("bmw512", hash);

	c11hash(&hash[0], &buf[0]);
	printpfx("c11", hash);

	cryptolight_hash(&hash[0], &buf[0], 76);
	printpfx("cryptolight", hash);

	cryptonight_hash(&hash[0], &buf[0], 76);
	printpfx("cryptonight", hash);

	memset(buf, 0, 180);
	decred_hash(&hash[0], &buf[0]);
	printpfx("decred", hash);

	deephash(&hash[0], &buf[0]);
	printpfx("deep", hash);
	evohash(&hash[0], &buf[0]);
	printpfx("evohash", hash);

	fresh_hash(&hash[0], &buf[0]);
	printpfx("fresh", hash);

	fugue256_hash(&hash[0], &buf[0], 32);
	printpfx("fugue256", hash);

	gostd_hash(&hash[0], &buf[0]);
	printpfx("gostcoin", hash);

	groestlhash(&hash[0], &buf[0]);
	printpfx("groestl", hash);

	heavycoin_hash(&hash[0], &buf[0], 32);
	printpfx("heavy", hash);

	hmq1725hash(&hash[0], &buf[0]);
	printpfx("hmq1725", hash);

	hsr_hash(&hash[0], &buf[0]);
	printpfx("hsr", hash);

	jha_hash(&hash[0], &buf[0]);
	printpfx("jha", hash);

	keccak256_hash(&hash[0], &buf[0]);
	printpfx("keccak", hash);

	sha3d_hash(&hash[0], &buf[0]);
	printpfx("sha3d", hash);
	
	memset(buf, 0, 128);
	lbry_hash(&hash[0], &buf[0]);
	printpfx("lbry", hash);

	luffa_hash(&hash[0], &buf[0]);
	printpfx("luffa", hash);

	lyra2re_hash(&hash[0], &buf[0]);
	printpfx("lyra2", hash);

	lyra2v2_hash(&hash[0], &buf[0]);
	printpfx("lyra2v2", hash);

	lyra2Z_hash(&hash[0], &buf[0]);
	printpfx("lyra2z", hash);

	myriadhash(&hash[0], &buf[0]);
	printpfx("myriad", hash);

	neoscrypt(&hash[0], &buf[0], 80000620);
	printpfx("neoscrypt", hash);

	nist5hash(&hash[0], &buf[0]);
	printpfx("nist5", hash);

	pentablakehash(&hash[0], &buf[0]);
	printpfx("pentablake", hash);

	phihash(&hash[0], &buf[0]);
	printpfx("phi", hash);

	polytimos_hash(&hash[0], &buf[0]);
	printpfx("polytimos", hash);

	quarkhash(&hash[0], &buf[0]);
	printpfx("quark", hash);

	qubithash(&hash[0], &buf[0]);
	printpfx("qubit", hash);
	
	sha256d_hash(&hash[0], &buf[0]);
	printpfx("sha256d", hash);

	sha256t_hash(&hash[0], &buf[0]);
	printpfx("sha256t", hash);

	blake2b_hash(&hash[0], &buf[0]);
	printpfx("sia", hash);

	sibhash(&hash[0], &buf[0]);
	printpfx("sib", hash);

	skeincoinhash(&hash[0], &buf[0]);
	printpfx("skein", hash);

	skein2hash(&hash[0], &buf[0]);
	printpfx("skein2", hash);

	skunk_hash(&hash[0], &buf[0]);
	printpfx("skunk", hash);

	s3hash(&hash[0], &buf[0]);
	printpfx("S3", hash);

	timetravel_hash(&hash[0], &buf[0]);
	printpfx("timetravel", hash);

	bitcore_hash(&hash[0], &buf[0]);
	printpfx("bitcore", hash);

	blake256hash(&hash[0], &buf[0], 8);
	printpfx("vanilla", hash);

	tribus_hash(&hash[0], &buf[0]);
	printpfx("tribus", hash);

	veltorhash(&hash[0], &buf[0]);
	printpfx("veltor", hash);

	wcoinhash(&hash[0], &buf[0]);
	printpfx("whirlpool", hash);

	//whirlxHash(&hash[0], &buf[0]);
	//printpfx("whirlpoolx", hash);

	x11evo_hash(&hash[0], &buf[0]);
	printpfx("x11evo", hash);

	hash0x10(&hash[0], &buf[0]);
	printpfx("0x10", hash);

	x11hash(&hash[0], &buf[0]);
	printpfx("X11", hash);

	x13hash(&hash[0], &buf[0]);
	printpfx("X13", hash);

	x14hash(&hash[0], &buf[0]);
	printpfx("X14", hash);

	x15hash(&hash[0], &buf[0]);
	printpfx("X15", hash);

	x16r_hash(&hash[0], &buf[0]);
	printpfx("X16R", hash);

	x16rt_hash(&hash[0], &buf[0]);
	printpfx("X16RT", hash);

	x16rv2_hash(&hash[0], &buf[0]);
	printpfx("X16Rv2", hash);

	x16s_hash(&hash[0], &buf[0]);
	printpfx("X16S", hash);

	x17hash(&hash[0], &buf[0]);
	printpfx("X17", hash);

	x21s_hash(&hash[0], &buf[0]);
	printpfx("X21S", hash);

	skydoge_hash(&hash[0], &buf[0]);
	printpfx("SkyDoge", hash);

	//memcpy(buf, zrtest, 80);
	zr5hash(&hash[0], &buf[0]);
	//zr5hash_pok(&hash[0], (uint32_t*) &buf[0]);
	printpfx("ZR5", hash);

	printf("\n");

	do_gpu_tests();

	free(scratchbuf);
}
