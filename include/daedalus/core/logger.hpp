#pragma once

// daedalus/core/logger.hpp
// Thin wrapper around spdlog providing a global logger for the engine.

#include <memory>
#include <string_view>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace daedalus::core {

class Logger {
public:
    static Logger& instance() {
        static Logger log;
        return log;
    }

    [[nodiscard]] spdlog::logger* get() noexcept { return logger_.get(); }

    void set_level(spdlog::level::level_enum level) {
        logger_->set_level(level);
    }

private:
    Logger() {
        logger_ = spdlog::stdout_color_mt("daedalus");
        logger_->set_level(spdlog::level::info);
        logger_->set_pattern("[%H:%M:%S.%e] [%^%l%$] [daedalus] %v");
    }

    std::shared_ptr<spdlog::logger> logger_;
};

} // namespace daedalus::core

// - Convenience macros -
#define DAEDALUS_LOG_TRACE(...)    daedalus::core::Logger::instance().get()->trace(__VA_ARGS__)
#define DAEDALUS_LOG_DEBUG(...)    daedalus::core::Logger::instance().get()->debug(__VA_ARGS__)
#define DAEDALUS_LOG_INFO(...)     daedalus::core::Logger::instance().get()->info(__VA_ARGS__)
#define DAEDALUS_LOG_WARN(...)     daedalus::core::Logger::instance().get()->warn(__VA_ARGS__)
#define DAEDALUS_LOG_ERROR(...)    daedalus::core::Logger::instance().get()->error(__VA_ARGS__)
#define DAEDALUS_LOG_CRITICAL(...) daedalus::core::Logger::instance().get()->critical(__VA_ARGS__)
