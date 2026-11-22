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

namespace toe_l10n {

inline bool isJapaneseUI() {
    return PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_JAPANESE;
}

inline const wchar_t* tr(const wchar_t* en, const wchar_t* ja) {
    return isJapaneseUI() ? ja : en;
}

} // namespace toe_l10n
