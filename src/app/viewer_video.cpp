/* SPDX-License-Identifier: Apache-2.0 */

#include <windows.h>
#include <mfplay.h>
#include <wrl.h>

#include <cwchar>
#include <filesystem>

namespace {
using Microsoft::WRL::ClassicCom;
using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Make;
using Microsoft::WRL::RuntimeClass;
using Microsoft::WRL::RuntimeClassFlags;

constexpr UINT player_event = WM_APP + 1;

class PlaybackCallback : public RuntimeClass<RuntimeClassFlags<ClassicCom>, IMFPMediaPlayerCallback> {
 public:
  HWND window = nullptr;

  void STDMETHODCALLTYPE OnMediaPlayerEvent(MFP_EVENT_HEADER *event) override
  {
    PostMessageW(window, player_event, event->eEventType, event->hrEvent);
  }
};

struct VideoWindow {
  ComPtr<IMFPMediaPlayer> player;
  unsigned loops = 0;
  bool restarting = false;
  bool failed = false;

  void update_title(HWND window) const
  {
    wchar_t title[160];
    swprintf_s(title, L"Photara Viewer | Video loop %u | Space pause / resume | R restart",
               loops + 1);
    SetWindowTextW(window, title);
  }

  void restart(HWND window)
  {
    PROPVARIANT start = {};
    start.vt = VT_I8;
    restarting = true;
    if (FAILED(player->SetPosition(MFP_POSITIONTYPE_100NS, &start))) {
      PostMessageW(window, player_event, MFP_EVENT_TYPE_ERROR, E_FAIL);
    }
  }
};

LRESULT CALLBACK video_window_proc(HWND window, UINT message, WPARAM key, LPARAM data)
{
  if (message == WM_NCCREATE) {
    const auto *creation = reinterpret_cast<const CREATESTRUCTW *>(data);
    SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(creation->lpCreateParams));
  }
  auto *video = reinterpret_cast<VideoWindow *>(GetWindowLongPtrW(window, GWLP_USERDATA));
  switch (message) {
    case WM_DESTROY:
      PostQuitMessage(0);
      return 0;
    case WM_SIZE:
      if (video && video->player && key != SIZE_MINIMIZED) {
        video->player->UpdateVideo();
      }
      break;
    case WM_PAINT: {
      PAINTSTRUCT paint;
      BeginPaint(window, &paint);
      if (video && video->player) {
        video->player->UpdateVideo();
      }
      EndPaint(window, &paint);
      return 0;
    }
    case WM_KEYDOWN:
      if (key == VK_ESCAPE) {
        DestroyWindow(window);
        return 0;
      }
      if (video && video->player && !(data & (LPARAM(1) << 30))) {
        if (key == VK_SPACE) {
          MFP_MEDIAPLAYER_STATE state;
          if (SUCCEEDED(video->player->GetState(&state))) {
            if (state == MFP_MEDIAPLAYER_STATE_PLAYING) {
              video->player->Pause();
            }
            else {
              video->player->Play();
            }
          }
          return 0;
        }
        if (key == 'R') {
          video->restart(window);
          return 0;
        }
      }
      break;
    case player_event:
      if (FAILED(HRESULT(data)) || key == MFP_EVENT_TYPE_ERROR) {
        video->failed = true;
        MessageBoxW(window, L"Video playback failed.", L"Photara Viewer", MB_ICONERROR);
        DestroyWindow(window);
        return 0;
      }
      if (key == MFP_EVENT_TYPE_PLAYBACK_ENDED) {
        ++video->loops;
        video->update_title(window);
        video->restart(window);
      }
      else if (key == MFP_EVENT_TYPE_POSITION_SET && video->restarting) {
        video->restarting = false;
        video->player->Play();
      }
      return 0;
  }
  return DefWindowProcW(window, message, key, data);
}
}  // namespace

int play_viewer_video(const char *filepath)
{
  std::error_code error;
  const auto path = std::filesystem::absolute(std::filesystem::u8path(filepath), error);
  if (error || !std::filesystem::is_regular_file(path, error)) {
    MessageBoxW(nullptr, L"Cannot find the video file.", L"Photara Viewer", MB_ICONERROR);
    return 1;
  }
  if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) {
    return 1;
  }

  VideoWindow video;
  WNDCLASSW settings = {};
  settings.lpfnWndProc = video_window_proc;
  settings.hInstance = GetModuleHandleW(nullptr);
  settings.lpszClassName = L"PhotaraViewerVideo";
  settings.hCursor = LoadCursor(nullptr, IDC_ARROW);
  settings.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
  RegisterClassW(&settings);
  HWND window = CreateWindowW(settings.lpszClassName, L"Photara Viewer",
                              WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                              1100, 670, nullptr, nullptr, settings.hInstance, &video);
  int exit_code = 1;
  if (window) {
    const auto callback = Make<PlaybackCallback>();
    callback->window = window;
    if (SUCCEEDED(MFPCreateMediaPlayer(path.c_str(), TRUE, 0, callback.Get(), window,
                                       video.player.GetAddressOf())))
    {
      video.update_title(window);
      ShowWindow(window, SW_SHOW);
      MSG message;
      BOOL result;
      while ((result = GetMessageW(&message, nullptr, 0, 0)) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
      }
      video.player->Shutdown();
      video.player.Reset();
      exit_code = result < 0 || video.failed ? 1 : 0;
    }
    else {
      MessageBoxW(window, L"Cannot open the video.", L"Photara Viewer", MB_ICONERROR);
      DestroyWindow(window);
    }
  }
  CoUninitialize();
  return exit_code;
}
