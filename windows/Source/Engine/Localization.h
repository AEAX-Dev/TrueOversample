//
//  Localization.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <atomic>
#include <cstdint>

namespace toe_l10n {

// 0 = System default, 1 = English, 2 = Japanese
inline std::atomic<int32_t>& languageOverride() {
    static std::atomic<int32_t> lang{ 0 };
    return lang;
}

inline void setLanguage(int32_t lang) {
    if (lang < 0 || lang > 2) lang = 0;
    languageOverride().store(lang, std::memory_order_relaxed);
}

inline bool isJapaneseUI() {
    int32_t lang = languageOverride().load(std::memory_order_relaxed);
    if (lang == 1) return false;
    if (lang == 2) return true;
    return PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_JAPANESE;
}

inline const wchar_t* tr(const wchar_t* en, const wchar_t* ja) {
    return isJapaneseUI() ? ja : en;
}

} // namespace toe_l10n
