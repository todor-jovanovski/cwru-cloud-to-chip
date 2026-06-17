plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.cwru.bearing"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.cwru.bearing"
        minSdk = 26          // BLE + modern runtime permissions
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    // Don't compress the .tflite model, it must be mmap-able by the interpreter.
    androidResources {
        noCompress += "tflite"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.3")

    // TFLite (LiteRT), interpreter runs the int8 model on-device.
    implementation("org.tensorflow:tensorflow-lite:2.16.1")

    // Nordic Android BLE library, robust BLE client for streamed windows from the ESP32.
    implementation("no.nordicsemi.android:ble:2.7.5")
}
