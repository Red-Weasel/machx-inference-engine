#pragma once

#include <cstdint>
#include <optional>

namespace ie {
// Only an unset limit disables byte admission. A measured zero is a real cap.
constexpr std::optional<uint64_t> fleet_byte_limit(uint64_t bytes, bool explicitly_set) {
    if (bytes || explicitly_set) return bytes;
    return std::nullopt;
}
constexpr std::optional<uint64_t> fleet_shrunk_limit(std::optional<uint64_t> limit, uint64_t bytes) {
    if (!limit) return std::nullopt;
    return *limit > bytes ? *limit - bytes : 0;
}
enum class FleetCardFit { Fits, Evict, Oversize };
constexpr FleetCardFit fleet_card_fit(uint64_t held, uint64_t need, std::optional<uint64_t> budget) {
    if (!budget) return FleetCardFit::Fits;
    if (need > *budget) return FleetCardFit::Oversize;
    return held > *budget - need ? FleetCardFit::Evict : FleetCardFit::Fits;
}
}  // namespace ie
