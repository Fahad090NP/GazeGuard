// Lightweight zero-dependency i18n dictionary for English, Arabic, Urdu, and Turkish with RTL.

// Supported UI locales and complete popup string contract
export type UiLocale = "en" | "ar" | "ur" | "tr";

export interface LocalizedStrings {
  appName: string;
  statusActive: string;
  statusPaused: string;
  statusWhitelisted: string;
  engineWebGpu: string;
  engineWasm: string;
  engineLoading: string;
  engineError: string;
  pause: string;
  resume: string;
  snooze5m: string;
  snooze15m: string;
  snooze1h: string;
  skipSite: string;
  enableHere: string;
  rescanPage: string;
  rescanDone: string;
  reloadTab: string;
  reloadHint: string;
  pausedBanner: string;
  snoozedBanner: string;
  resetStats: string;
  resetDefaults: string;
  resetDone: string;
  addSite: string;
  addSitePlaceholder: string;
  siteAlreadyAdded: string;
  siteInvalid: string;
  pageBlurred: string;
  customPreset: string;
  advancedTuning: string;
  remove: string;
  statScanned: string;
  statBlurred: string;
  statCache: string;
  statAvgLatency: string;
  skippedSites: string;
  retryEngine: string;
  modeFull: string;
  modeRegion: string;
  styleBlur: string;
  styleDarkBlur: string;
  styleSolid: string;
  presetModest: string;
  presetStrict: string;
  presetNsfw: string;
  labelStrictness: string;
  labelBlurRadius: string;
  labelVideoFps: string;
  labelHoverDelay: string;
  labelMinSize: string;
  tipModeFull: string;
  tipModeRegion: string;
  tipStrictness: string;
  tipBlurryStart: string;
  tipMinSize: string;
  tipVideoFps: string;
  shortcutPause: string;
  shortcutMode: string;
  toggleFemaleFaces: string;
  toggleMaleFaces: string;
  toggleNsfw: string;
  toggleImages: string;
  toggleVideos: string;
  toggleBackgrounds: string;
  toggleGrayscale: string;
  toggleBlurryStart: string;
  toggleRevealImages: string;
  toggleRevealVideos: string;
  siteOverride: string;
  siteDefault: string;
  clearOverride: string;
}

// Default English UI strings and control tooltips
const EN: LocalizedStrings = {
  appName: "GazeGuard",
  statusActive: "Active",
  statusPaused: "Paused",
  statusWhitelisted: "Whitelisted",
  engineWebGpu: "WebGPU",
  engineWasm: "WASM",
  engineLoading: "Warming",
  engineError: "Error",
  pause: "Pause",
  resume: "Resume",
  snooze5m: "5m",
  snooze15m: "15m",
  snooze1h: "1h",
  skipSite: "Skip Site",
  enableHere: "Enable Here",
  rescanPage: "Re-scan",
  rescanDone: "Done",
  reloadTab: "Reload",
  reloadHint: "Reload tab to activate",
  pausedBanner: "Protection is paused — media is not being blurred.",
  snoozedBanner: "Protection snoozed until",
  resetStats: "Reset Stats",
  resetDefaults: "Reset Defaults",
  resetDone: "Reset!",
  addSite: "Add",
  addSitePlaceholder: "example.com",
  siteAlreadyAdded: "Already covered by skipped sites",
  siteInvalid: "Enter a valid domain (e.g. example.com)",
  pageBlurred: "blurred here",
  customPreset: "Custom",
  advancedTuning: "Advanced Tuning",
  remove: "Remove",
  statScanned: "Scanned",
  statBlurred: "Blurred",
  statCache: "Cache",
  statAvgLatency: "Avg / Item",
  skippedSites: "Skipped Sites",
  retryEngine: "Engine error — click to retry warmup",
  // English control labels, tooltips, and per-site override text
  modeFull: "Full Blur (Zero-Leak)",
  modeRegion: "Smart Region",
  styleBlur: "Blur",
  styleDarkBlur: "Dark Blur",
  styleSolid: "Solid Cover",
  presetModest: "Modest",
  presetStrict: "Strict",
  presetNsfw: "NSFW",
  labelStrictness: "Strictness",
  labelBlurRadius: "Blur Radius",
  labelVideoFps: "Video Scan Rate",
  labelHoverDelay: "Hover Reveal Delay",
  labelMinSize: "Min Media Size",
  tipModeFull: "Blurs the whole image or video for maximum protection.",
  tipModeRegion: "Blurs only detected people while NSFW blurs full media.",
  tipStrictness: "Higher values catch more borderline faces and content.",
  tipBlurryStart: "Keeps new media blurred until local AI finishes scanning.",
  tipMinSize: "Skips small icons and thumbnails below this pixel size.",
  tipVideoFps: "Maximum video frames analyzed per second.",
  shortcutPause: "Pause",
  shortcutMode: "Mode",
  toggleFemaleFaces: "Female Faces",
  toggleMaleFaces: "Male Faces",
  toggleNsfw: "NSFW",
  toggleImages: "Images",
  toggleVideos: "Videos",
  toggleBackgrounds: "Backgrounds",
  toggleGrayscale: "Grayscale",
  toggleBlurryStart: "Blurry Start",
  toggleRevealImages: "Hover Images",
  toggleRevealVideos: "Hover Videos",
  siteOverride: "Site Rules",
  siteDefault: "Default",
  clearOverride: "Clear",
};

// Arabic (RTL) UI translations inheriting English fallback for technical acronyms
const AR: LocalizedStrings = {
  ...EN,
  statusActive: "نشط",
  statusPaused: "متوقف",
  statusWhitelisted: "مستثنى",
  engineLoading: "جاري التحميل",
  engineError: "خطأ",
  pause: "إيقاف مؤقت",
  resume: "استئناف",
  snooze5m: "5د",
  snooze15m: "15د",
  snooze1h: "1س",
  skipSite: "تخطي الموقع",
  enableHere: "تفعيل هنا",
  rescanPage: "إعادة فحص",
  rescanDone: "تم",
  reloadTab: "إعادة تحميل",
  reloadHint: "أعد تحميل الصفحة للتفعيل",
  pausedBanner: "الحماية متوقفة مؤقتاً — لا يتم تمويه الوسائط.",
  snoozedBanner: "الحماية مؤجلة حتى",
  resetStats: "تصفير الإحصائيات",
  resetDefaults: "استعادة الافتراضي",
  resetDone: "تمت الاستعادة!",
  addSite: "إضافة",
  siteAlreadyAdded: "الموقع مستثنى بالفعل",
  siteInvalid: "أدخل نطاقاً صالحاً مثل example.com",
  pageBlurred: "تم تمويهه هنا",
  customPreset: "مخصص",
  advancedTuning: "إعدادات متقدمة",
  remove: "إزالة",
  statScanned: "مفحوص",
  statBlurred: "مموه",
  statCache: "الذاكرة",
  statAvgLatency: "المتوسط",
  skippedSites: "المواقع المستثناة",
  retryEngine: "خطأ في المحرك — انقر لإعادة المحاولة",
  modeFull: "تمويه كامل (أمان أقصى)",
  modeRegion: "تمويه ذكي للمنطقة",
  styleBlur: "تمويه",
  styleDarkBlur: "تمويه داكن",
  styleSolid: "غطاء صلب",
  presetModest: "محتشم",
  presetStrict: "صارم",
  presetNsfw: "غير لائق",
  labelStrictness: "درجة الصرامة",
  labelBlurRadius: "شدة التمويه",
  labelVideoFps: "معدل فحص الفيديو",
  labelHoverDelay: "تأخير الإظهار عند التمرير",
  labelMinSize: "أقل حجم للوسائط",
  shortcutPause: "إيقاف",
  shortcutMode: "الوضع",
  // Localized Arabic action and detection labels
  toggleFemaleFaces: "وجوه النساء",
  toggleMaleFaces: "وجوه الرجال",
  toggleNsfw: "محتوى غير لائق",
  toggleImages: "الصور",
  toggleVideos: "الفيديو",
  toggleBackgrounds: "الخلفيات",
  toggleGrayscale: "تدرج رمادي",
  toggleBlurryStart: "تمويه مبدئي",
  toggleRevealImages: "إظهار الصور",
  toggleRevealVideos: "إظهار الفيديو",
  siteOverride: "قواعد الموقع",
  siteDefault: "افتراضي",
  clearOverride: "مسح",
};

// Urdu (RTL) UI translations inheriting English fallback for technical acronyms
const UR: LocalizedStrings = {
  ...EN,
  statusActive: "فعال",
  statusPaused: "معطل",
  statusWhitelisted: "مستثنیٰ",
  engineLoading: "تیاری",
  engineError: "خرابی",
  pause: "وقفہ",
  resume: "بحال کریں",
  snooze5m: "5م",
  snooze15m: "15م",
  snooze1h: "1گھ",
  skipSite: "سائٹ چھوڑیں",
  enableHere: "یہاں فعال کریں",
  rescanPage: "دوبارہ اسکین",
  rescanDone: "مکمل",
  reloadTab: "ری لوڈ",
  reloadHint: "فعال کرنے کے لیے ٹیب ری لوڈ کریں",
  pausedBanner: "حفاظت موقوف ہے — تصاویر دھندلی نہیں ہو رہیں۔",
  snoozedBanner: "حفاظت مؤخر ہے تا وقت",
  resetStats: "اعداد صاف کریں",
  resetDefaults: "ڈیفالٹ بحال کریں",
  resetDone: "بحال ہو گیا!",
  addSite: "شامل کریں",
  siteAlreadyAdded: "پہلے سے فہرست میں شامل ہے",
  siteInvalid: "درست ڈومین درج کریں (مثلاً example.com)",
  pageBlurred: "یہاں دھندلا کیا گیا",
  customPreset: "حسب ضرورت",
  advancedTuning: "ایڈوانس سیٹنگز",
  remove: "ہٹائیں",
  statScanned: "اسکین",
  statBlurred: "دھندلے",
  statCache: "کیش",
  statAvgLatency: "اوسط وقت",
  skippedSites: "مستثنیٰ سائٹس",
  retryEngine: "انجن خرابی — دوبارہ کوشش کریں",
  modeFull: "مکمل دھندلاپن",
  modeRegion: "اسمارٹ ریجن",
  styleBlur: "دھندلا",
  styleDarkBlur: "گہرا دھندلا",
  styleSolid: "ٹھوس پردہ",
  presetModest: "معتدل",
  presetStrict: "سخت",
  presetNsfw: "نازیبا",
  labelStrictness: "سختی کی سطح",
  labelBlurRadius: "دھندلاپن شدت",
  labelVideoFps: "ویڈیو اسکین ریٹ",
  labelHoverDelay: "ماؤس ظاہر تاخیر",
  labelMinSize: "کم از کم سائز",
  shortcutPause: "وقفہ",
  shortcutMode: "موڈ",
  toggleFemaleFaces: "خواتین کے چہرے",
  toggleMaleFaces: "مردوں کے چہرے",
  toggleNsfw: "نازیبا مواد",
  toggleImages: "تصاویر",
  toggleVideos: "ویڈیوز",
  toggleBackgrounds: "پس منظر",
  toggleGrayscale: "گرے اسکیل",
  toggleBlurryStart: "ابتدائی دھندلاپن",
  toggleRevealImages: "تصاویر ظاہر",
  toggleRevealVideos: "ویڈیوز ظاہر",
  siteOverride: "سائٹ اصول",
  siteDefault: "ڈیفالٹ",
  clearOverride: "صاف کریں",
};

// Turkish UI translations inheriting English fallback for technical acronyms
const TR: LocalizedStrings = {
  ...EN,
  statusActive: "Aktif",
  statusPaused: "Duraklatıldı",
  statusWhitelisted: "İzinli",
  engineLoading: "Hazırlanıyor",
  engineError: "Hata",
  pause: "Duraklat",
  resume: "Devam Et",
  snooze5m: "5dk",
  snooze15m: "15dk",
  snooze1h: "1sa",
  skipSite: "Siteyi Atla",
  enableHere: "Burada Aç",
  rescanPage: "Yeniden Tara",
  rescanDone: "Tamam",
  reloadTab: "Yenile",
  reloadHint: "Etkinleştirmek için sekmeyi yenile",
  pausedBanner: "Koruma duraklatıldı — medya bulanıklaştırılmıyor.",
  snoozedBanner: "Koruma şu saate kadar ertelendi:",
  resetStats: "İstatistikleri Sıfırla",
  resetDefaults: "Varsayılana Dön",
  resetDone: "Sıfırlandı!",
  addSite: "Ekle",
  siteAlreadyAdded: "Zaten izinli sitelerde",
  siteInvalid: "Geçerli bir alan adı girin (ör. example.com)",
  pageBlurred: "burada bulanık",
  customPreset: "Özel",
  advancedTuning: "Gelişmiş Ayarlar",
  remove: "Kaldır",
  statScanned: "Taranan",
  statBlurred: "Bulanık",
  statCache: "Önbellek",
  statAvgLatency: "Ort. Süre",
  skippedSites: "Atlanan Siteler",
  retryEngine: "Motor hatası — yeniden denemek için tıkla",
  modeFull: "Tam Bulanık (Tam Koruma)",
  modeRegion: "Akıllı Bölge",
  styleBlur: "Bulanık",
  styleDarkBlur: "Koyu Bulanık",
  styleSolid: "Düz Kapak",
  presetModest: "Dengeli",
  presetStrict: "Sıkı",
  presetNsfw: "NSFW",
  // Localized Turkish control labels and per-site overrides
  labelStrictness: "Hassasiyet",
  labelBlurRadius: "Bulanıklık",
  labelVideoFps: "Video Tarama Hızı",
  labelHoverDelay: "Üzerine Gelme Gecikmesi",
  labelMinSize: "Min Medya Boyutu",
  shortcutPause: "Duraklat",
  shortcutMode: "Mod",
  toggleFemaleFaces: "Kadın Yüzleri",
  toggleMaleFaces: "Erkek Yüzleri",
  toggleNsfw: "NSFW",
  toggleImages: "Görseller",
  toggleVideos: "Videolar",
  toggleBackgrounds: "Arka Planlar",
  toggleGrayscale: "Gri Ton",
  toggleBlurryStart: "Ön Bulanık",
  toggleRevealImages: "Görsel Aç",
  toggleRevealVideos: "Video Aç",
  siteOverride: "Site Kuralları",
  siteDefault: "Varsayılan",
  clearOverride: "Temizle",
};

const DICTIONARIES: Record<UiLocale, LocalizedStrings> = {
  en: EN,
  ar: AR,
  ur: UR,
  tr: TR,
};

// Detect the closest supported UI locale from the browser language tag
export function detectUiLocale(rawLang?: string): UiLocale {
  const lang = (
    rawLang ?? (typeof navigator === "undefined" ? "en" : navigator.language)
  ).toLowerCase();
  if (lang.startsWith("ar")) return "ar";
  if (lang.startsWith("ur")) return "ur";
  if (lang.startsWith("tr")) return "tr";
  return "en";
}

export function isRtlLocale(locale: UiLocale): boolean {
  return locale === "ar" || locale === "ur";
}

export function getUiStrings(locale: UiLocale): LocalizedStrings {
  switch (locale) {
    case "ar": {
      return DICTIONARIES.ar;
    }
    case "ur": {
      return DICTIONARIES.ur;
    }
    case "tr": {
      return DICTIONARIES.tr;
    }
    case "en": {
      return DICTIONARIES.en;
    }
  }
}
