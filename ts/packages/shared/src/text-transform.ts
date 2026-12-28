/** Only complete, closed instructions can skip the model. A substring match
 * in an example, a longer task, or a write request is not a text operation. */
export function resolveTextTransform(query: string): { answer: string; guard: string } | undefined {
  if (query.length > 512) return;
  const q = query.trim().replace(/^(?:请|麻烦)/u, "");
  const simple =
    /^(?:把|将)\s*["“']?([A-Za-z]+)["”']?\s*转(?:成|为)?([大小])写(?:[，,。]\s*(?:只|仅)输出(?:转换后的)?(?:英文单词|单词|结果)(?:[，,](?:不要|不加)(?:标点|解释|标点或解释))?)?[。.!！]?$/u.exec(
      q,
    );
  if (simple)
    return simple[2] === "大"
      ? { answer: simple[1]!.toUpperCase(), guard: "uppercase-transform" }
      : { answer: simple[1]!.toLowerCase(), guard: "lowercase-transform" };
  const sort =
    /^(?:把(?:下面|以下)?(?:[一二三四五六七八九十\d]+个)?(?:词|单词))?(?:按字母(?:顺序)?排序|alphabetical(?: sort)?)[：:]\s*([A-Za-z]+(?:\s*[,，]\s*[A-Za-z]+)+)[。.!！]?$/iu.exec(
      q,
    );
  if (sort)
    return {
      answer: sort[1]!
        .split(/\s*[,，]\s*/u)
        .sort((a, b) => a.localeCompare(b, "en"))
        .join(", "),
      guard: "alphabetical-sort",
    };
  const core = q
    .replace(
      /[，,。]\s*(?:请)?(?:只|仅)(?:需)?输出(?:去重后的)?(?:结果|大写字母串|字母串|数字串)(?:[，,](?:不要|不加)(?:标点|解释|标点或解释))?[。！!]?$/u,
      "",
    )
    .trim();
  const reversal =
    /^(?:把|将)?(?:数字串|字符串|字母串)?\s*["“']?([a-zA-Z0-9]+)["”']?\s*(?:逐位|逐字符)?(?:倒序|逆序|反转)(?:输出)?(?:[，,]保留(?:所有|全部)?(?:(\d+|[一二三四五六七八九十])位|前导零|位数))?[。！!]?$/u.exec(
      core,
    );
  if (reversal) {
    if (
      /去重/u.test(q) ||
      (/大写字母串/u.test(q) && /[^A-Z]/u.test(reversal[1]!)) ||
      (/数字串/u.test(q) && /[^0-9]/u.test(reversal[1]!))
    )
      return;
    const count = reversal[2];
    if (count && (Number(count) || "零一二三四五六七八九十".indexOf(count)) !== reversal[1]!.length)
      return;
    return { answer: [...reversal[1]!].reverse().join(""), guard: "reverse-string" };
  }
  const unique =
    /^(?:从左到右)?(?:只保留每个(?:字母|字符|数字)首次出现(?:的位置)?|按首次出现(?:的)?顺序去重|按原顺序去重)[。:：，,]\s*(?:输入(?:为|是|[:：]))?\s*([a-zA-Z0-9]+)[。！!]?$/u.exec(
      core,
    );
  if (
    unique &&
    !(/位置/u.test(q) && !/(?:字母串|数字串|字符串)/u.test(q)) &&
    !(/大写字母串/u.test(q) && /[^A-Z]/u.test(unique[1]!)) &&
    !(/数字串/u.test(q) && /[^0-9]/u.test(unique[1]!))
  )
    return { answer: [...new Set(unique[1]!)].join(""), guard: "stable-unique" };
  return undefined;
}
