plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    // Do not compress the model; it is mmap-ed straight from the APK.
    androidResources { noCompress += "onnx" }

    namespace = "com.eegdrone.ssvepprobe"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.eegdrone.ssvepprobe"
        // Rokid Glasses run YodaOS-Sprite = AOSP Android Go, API 31.
        minSdk = 31
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        // The glasses are arm64. Shipping x86, x86_64 and armeabi-v7a as well cost 23 MB of a
        // 46 MB APK and pushed the package past the ~32 MB the CXR upload transport accepts —
        // installApp then simply never called back, because the client sets no timeout.
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    buildTypes {
        // Debug-signed on purpose: that is what both `adb install` and CXR-L's
        // installApp(path:) accept, and it needs no keystore setup.
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // BUNDLED face detection: the model ships inside the APK. The Play-Services variant
    // (com.google.android.gms:play-services-mlkit-face-detection) would be smaller but needs
    // GMS, and this is AOSP Android Go — GMS may simply not be there. A missing-GMS failure
    // looks exactly like "no faces found", which is the kind of ambiguity worth paying a few
    // megabytes to avoid.
    // YuNet on ONNX Runtime replaces ML Kit. Measured on a real photo: ML Kit's BlazeFace
    // lineage is tuned for selfie distances, and this camera is 93 deg wide, so faces are small
    // — exactly where that family is weakest. YuNet is 232 KB against ML Kit's 20 MB of arm64
    // payload and is built for the small-face regime.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")
}
