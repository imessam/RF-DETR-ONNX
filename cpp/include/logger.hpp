#pragma once

#ifdef HAS_EXTERNAL_LOGGER
#include <logger.h>
#else

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace logger {

enum class Level { DEBUG, INFO, WARN, ERR };

namespace detail {

inline auto levelToString(Level level) -> const char * {
  switch (level) {
  case Level::DEBUG:
    return "DEBUG";
  case Level::INFO:
    return "INFO";
  case Level::WARN:
    return "WARN";
  case Level::ERR:
    return "ERROR";
  }
  return "INFO";
}

inline auto timestamp() -> std::string {
  using clock = std::chrono::system_clock;
  const auto now = clock::now();
  const std::time_t t = clock::to_time_t(now);
  std::tm tm_buf{};
#ifdef _WIN32
  localtime_s(&tm_buf, &t);
#else
  localtime_r(&t, &tm_buf);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%H:%M:%S");
  return oss.str();
}

inline auto logMutex() -> std::mutex & {
  static std::mutex mtx;
  return mtx;
}

inline void emit(Level level, std::string_view sender,
                 std::string_view message) {
  std::lock_guard<std::mutex> lock(logMutex());
  std::ostream &os =
      (level == Level::WARN || level == Level::ERR) ? std::cerr : std::cout;
  os << "[" << timestamp() << "][" << levelToString(level) << "][" << sender
     << "] " << message;
  if (message.empty() || message.back() != '\n') {
    os << '\n';
  }
}

} // namespace detail

/**
 * @brief Lightweight stream helper matching imessam/Logger's LogStream API.
 */
class LogStream {
public:
  LogStream(Level level, std::string_view sender)
      : _level(level), _sender(sender) {}

  ~LogStream() { detail::emit(_level, _sender, _oss.str()); }

  LogStream(const LogStream &) = delete;
  auto operator=(const LogStream &) -> LogStream & = delete;
  LogStream(LogStream &&) = default;
  auto operator=(LogStream &&) -> LogStream & = default;

  template <typename T> auto operator<<(const T &val) -> LogStream & {
    _oss << val;
    return *this;
  }

  auto operator<<(std::ostream &(*manip)(std::ostream &)) -> LogStream & {
    _oss << manip;
    return *this;
  }

private:
  Level _level;
  std::string _sender;
  std::ostringstream _oss;
};

[[nodiscard]] inline auto debug(std::string_view sender) -> LogStream {
  return LogStream(Level::DEBUG, sender);
}

[[nodiscard]] inline auto info(std::string_view sender) -> LogStream {
  return LogStream(Level::INFO, sender);
}

[[nodiscard]] inline auto warn(std::string_view sender) -> LogStream {
  return LogStream(Level::WARN, sender);
}

[[nodiscard]] inline auto err(std::string_view sender) -> LogStream {
  return LogStream(Level::ERR, sender);
}

} // namespace logger

#endif // HAS_EXTERNAL_LOGGER
