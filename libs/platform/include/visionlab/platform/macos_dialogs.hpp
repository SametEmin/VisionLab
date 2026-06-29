#pragma once
#include <string>

// Native macOS dialogs (implemented in macos_dialogs.mm).
std::string macos_open_video_dialog();
std::string macos_save_panel(const char* default_name = "output.mp4");
void macos_reveal_in_finder(const char* path);
void macos_open_path(const char* path);
void macos_alert(const char* title, const char* message);
