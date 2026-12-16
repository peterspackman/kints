#pragma once
// Device workspace: one allocation made up front (plan creation), handed out
// as a stack. Calls take what they need and release it on return, so repeated
// calls never allocate and the peak footprint is fixed and known.
#include <kint/core/config.h>
#include <stdexcept>
#include <string>

namespace kint {

template <typename T>
using UView = Kokkos::View<T *, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

class Workspace {
public:
  Workspace() = default;
  explicit Workspace(size_t bytes)
      : m_buf(Kokkos::view_alloc("kint::workspace", Kokkos::WithoutInitializing), bytes) {}

  size_t capacity() const { return m_buf.extent(0); }
  size_t used() const { return m_top; }
  size_t available() const { return capacity() - m_top; }
  size_t high_water() const { return m_high; }

  template <typename T> UView<T> take(size_t n) {
    const size_t start = (m_top + 255) & ~size_t(255);
    const size_t end = start + n * sizeof(T);
    if (end > capacity())
      throw std::runtime_error("kint::Workspace: need " + std::to_string(end) + " bytes, have " +
                               std::to_string(capacity()));
    m_top = end;
    m_high = std::max(m_high, m_top);
    return UView<T>(reinterpret_cast<T *>(m_buf.data() + start), n);
  }

  // Restores the stack to where it was when the frame was made.
  class Frame {
  public:
    explicit Frame(Workspace &w) : m_w(w), m_mark(w.m_top) {}
    ~Frame() { m_w.m_top = m_mark; }
    Frame(const Frame &) = delete;
    Frame &operator=(const Frame &) = delete;

  private:
    Workspace &m_w;
    size_t m_mark;
  };

  // Bytes `take` needs for n elements of T, including alignment padding.
  template <typename T> static size_t bytes_for(size_t n) {
    return ((n * sizeof(T)) + 255) & ~size_t(255);
  }

private:
  Kokkos::View<char *, MemSpace> m_buf;
  size_t m_top{0}, m_high{0};
};

} // namespace kint
