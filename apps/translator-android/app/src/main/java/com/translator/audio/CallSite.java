package com.translator.audio;

import android.net.Uri;

import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import okhttp3.HttpUrl;

enum CallSite {
    TELEGRAM("Telegram", "https://web.telegram.org", R.string.web_call_chat),
    WHATSAPP("WhatsApp", "https://web.whatsapp.com", R.string.web_call_chat),
    MEET("Google Meet", "https://meet.google.com", R.string.web_call_meeting),
    ZOOM("Zoom", "https://app.zoom.us", R.string.web_call_meeting);

    private static final Pattern MEET_CODE = Pattern.compile("([a-z]{3})-?([a-z]{4})-?([a-z]{3})");
    private static final Pattern ZOOM_LINK = Pattern.compile("/(?:j/|wc/join/)([0-9]{9,11})/?|/wc/([0-9]{9,11})/join/?");

    final String title;
    final String origin;
    final int instructions;

    CallSite(String title, String origin, int instructions) {
        this.title = title;
        this.origin = origin;
        this.instructions = instructions;
    }

    // Rebuild the destination instead of loading a pasted URL or its redirect parameters.
    String joinUrl(String input) {
        if (this == TELEGRAM) return origin + "/k/";
        if (this == WHATSAPP) return origin + "/";
        String code = input.trim();
        if (code.isEmpty() || code.length() > 4096) return null;
        int slash = code.indexOf('/');
        if (slash > 0 && code.charAt(slash - 1) != ':') code = "https://" + code;
        HttpUrl link = HttpUrl.parse(code);
        if (link != null && (!link.isHttps() || link.port() != 443 || !link.username().isEmpty()
                || !link.password().isEmpty() || code.indexOf('\\') >= 0)) return null;
        if (this == MEET) {
            if (link != null) {
                if (!link.host().equals("meet.google.com")) return null;
                code = link.encodedPath().substring(1).replaceFirst("/$", "");
            }
            Matcher match = MEET_CODE.matcher(code.toLowerCase(Locale.ROOT));
            return match.matches() ? origin + "/" + match.replaceFirst("$1-$2-$3") : null;
        }
        if (link != null) {
            if (!link.host().equals("zoom.us") && !link.host().endsWith(".zoom.us")) return null;
            Matcher match = ZOOM_LINK.matcher(link.encodedPath());
            if (!match.matches()) return null;
            code = match.group(1) != null ? match.group(1) : match.group(2);
        } else {
            code = code.replace(" ", "").replace("-", "");
            if (!code.matches("[0-9]{9,11}")) return null;
        }
        HttpUrl.Builder url = HttpUrl.get(origin + "/wc/" + code + "/join").newBuilder();
        if (link != null) {
            String passcode = link.queryParameter("pwd");
            if (passcode != null) url.addQueryParameter("pwd", passcode);
        }
        return url.build().toString();
    }

    boolean allows(Uri uri, String startUrl) {
        if (!"https".equals(uri.getScheme()) || !origin.equals("https://" + uri.getEncodedAuthority())) return false;
        String path = uri.getEncodedPath();
        if (path == null || uri.getPathSegments().contains("..")) return false;
        return switch (this) {
            case TELEGRAM -> path.startsWith("/k/");
            case WHATSAPP -> true;
            case MEET, ZOOM -> path.equals(Uri.parse(startUrl).getEncodedPath());
        };
    }
}
