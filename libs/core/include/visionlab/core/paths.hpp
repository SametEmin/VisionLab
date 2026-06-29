#pragma once
#include <filesystem>
#include <string>

std::filesystem::path visionlab_resource_root();
std::string visionlab_model(const std::string& relative);
std::string visionlab_ensure_dir(const std::string& name);
