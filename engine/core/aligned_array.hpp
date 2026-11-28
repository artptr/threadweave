#pragma once

#include "core/types.hpp"

#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace tw {

// Cache-line aligned growable array for trivially copyable data.
//
// Unlike std::vector, resize() never initializes new elements and never shrinks capacity,
// so per-frame buffers can be resized every frame without touching the allocator once warm.
template <class T>
class AlignedArray {
    static_assert(std::is_trivially_copyable_v<T>, "AlignedArray holds POD-like data only");

public:
    AlignedArray() = default;
    explicit AlignedArray(usize n) { resize(n); }
    ~AlignedArray() { release(); }

    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    AlignedArray(AlignedArray&& o) noexcept { swap(o); }
    AlignedArray& operator=(AlignedArray&& o) noexcept {
        if (this != &o) {
            release();
            swap(o);
        }
        return *this;
    }

    void reserve(usize n) {
        if (n <= capacity_) return;
        T* p = static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{kCacheLine}));
        if (size_) std::memcpy(static_cast<void*>(p), data_, size_ * sizeof(T));
        release_storage();
        data_ = p;
        capacity_ = n;
    }

    // Contents of newly exposed elements are unspecified.
    void resize(usize n) {
        if (n > capacity_) reserve(n + n / 2);
        size_ = n;
    }

    void fill(const T& v) {
        for (usize i = 0; i < size_; ++i) data_[i] = v;
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    usize size() const { return size_; }
    usize capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }
    T& operator[](usize i) { return data_[i]; }
    const T& operator[](usize i) const { return data_[i]; }
    T* begin() { return data_; }
    T* end() { return data_ + size_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + size_; }

private:
    void swap(AlignedArray& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        std::swap(capacity_, o.capacity_);
    }
    void release_storage() {
        if (data_) ::operator delete(data_, std::align_val_t{kCacheLine});
    }
    void release() {
        release_storage();
        data_ = nullptr;
        size_ = capacity_ = 0;
    }

    T* data_ = nullptr;
    usize size_ = 0;
    usize capacity_ = 0;
};

} // namespace tw
