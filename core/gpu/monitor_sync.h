#pragma once

// Include after miner.h. Protect the sampling predicate and its notification
// with the same mutex. Never hold it across driver calls or sleeps.
namespace gpu_monitor {
inline void set_sampling(monitor_info &m, bool active)
{
    pthread_mutex_lock(&m.lock);
    m.sampling_flag = active;
    if (active) pthread_cond_signal(&m.sampling_signal);
    pthread_mutex_unlock(&m.lock);
}

inline bool wait_for_scan(monitor_info &m, const volatile bool &stopping)
{
    pthread_mutex_lock(&m.lock);
    while (!m.sampling_flag && !stopping)
        pthread_cond_wait(&m.sampling_signal, &m.lock);
    const bool ready = !stopping;
    pthread_mutex_unlock(&m.lock);
    return ready;
}

inline bool sampling(monitor_info &m)
{
    pthread_mutex_lock(&m.lock);
    const bool active = m.sampling_flag;
    pthread_mutex_unlock(&m.lock);
    return active;
}

// The caller sets abort_flag before waking all devices. A wait started
// after this broadcast observes shutdown without needing a second signal.
inline void wake_shutdown(monitor_info &m)
{
    pthread_mutex_lock(&m.lock);
    m.sampling_flag = false;
    pthread_cond_broadcast(&m.sampling_signal);
    pthread_mutex_unlock(&m.lock);
}
}
