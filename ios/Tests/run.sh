#!/bin/zsh
# ios/Tests/run.sh [before]
# 把要測的 Swift 檔和 ios/Tests/*.swift 一起編成模擬器的執行檔，在一台開著的模擬器上跑（SIM=<UDID>，沒給就用第一台開著的）。
# before：拿 git HEAD 的 LensSurvey.swift 只跑鏡頭挑選那幾個（新的介面舊版沒有），看舊版是不是失敗。
set -e
FAILED=0
HERE=${0:A:h}
APP=$HERE/../TCGGrader
OUT=${OUT:-$(mktemp -d)}
SIM=${SIM:-$(xcrun simctl list devices booted | grep -oE '[0-9A-F-]{36}' | head -1)}
[[ -n $SIM ]] || { echo "沒有開著的模擬器"; exit 2 }
SDK=$(xcrun --sdk iphonesimulator --show-sdk-path)
TARGET=arm64-apple-ios18.0-simulator
if [[ $1 == before ]]; then
  git -C $HERE/.. show HEAD:ios/TCGGrader/LensSurvey.swift > $OUT/LensSurvey_HEAD.swift
  SRC=($OUT/LensSurvey_HEAD.swift $HERE/Harness.swift $HERE/LensPickTests.swift $HERE/main.swift)
  FLAGS=(-D BEFORE)
  # HEAD 的 LensSurvey 用到 CameraController.focusMargin：補一個一樣的值，不帶整個相機
  print 'enum CameraController { static let focusMargin = 1.15 }' > $OUT/shim.swift
  SRC+=($OUT/shim.swift)
else
  SRC=($APP/LensPlan.swift $APP/LensSurvey.swift $APP/ScanFlow.swift $APP/Draft.swift $APP/CardFinder.swift $APP/PhotoCrop.swift $APP/OutboxRecord.swift $APP/Outbox.swift $APP/ServerAPI.swift $APP/MacFinder.swift $APP/TimingLog.swift $APP/FringeScreen.swift $HERE/*.swift)
  FLAGS=()
fi
xcrun -sdk iphonesimulator swiftc -target $TARGET -sdk $SDK $FLAGS -o $OUT/tests $SRC
xcrun simctl spawn $SIM $OUT/tests || FAILED=1
# 條紋掃描的說明不能再說「Mac 可能還不收」（Mac 已經收了）
if [[ $1 == before ]]; then
  SRCTEXT=$(git -C $HERE/.. show HEAD:ios/TCGGrader/FringeScan.swift HEAD:ios/TCGGrader/TCGGraderApp.swift)
else
  SRCTEXT=$(cat $APP/*.swift)
fi
if print -r -- "$SRCTEXT" | grep -q "可能還不收"; then echo "FAIL  條紋掃描的說明還在說 Mac 可能還不收"; FAILED=1; else echo "PASS  條紋掃描的說明不再說 Mac 可能還不收"; fi
# 不叫使用者改房間或燈光（條紋掃描以前寫過「房間暗一點、關掉檯燈」）
if [[ $1 == before ]]; then
  SRCTEXT=$(git -C $HERE/.. show HEAD:ios/TCGGrader/FringeScan.swift HEAD:ios/TCGGrader/CaptureView.swift)
fi
if print -r -- "$SRCTEXT" | grep -qE "房間暗|檯燈|關燈|移動燈"; then echo "FAIL  還有叫使用者改房間或燈光的字"; FAILED=1; else echo "PASS  沒有叫使用者改房間或燈光"; fi
# 相機的回報不用 DispatchGroup 等：iOS 沒有呼叫某一個回報就把它丟掉的話，group 還沒 leave 就被釋放，app 會當掉（模擬器沒有相機，只能看程式）
if [[ $1 != before ]]; then
  if grep -q "DispatchGroup()" $APP/*.swift; then echo "FAIL  還有用 DispatchGroup 等的"; FAILED=1; else echo "PASS  沒有用 DispatchGroup 等"; fi
fi
exit ${FAILED:-0}
