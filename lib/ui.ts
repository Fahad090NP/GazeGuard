// Shared React class-name composition helper.

// Drop false/undefined tokens so conditional class flags stay composable

export function cx(
  ...classes: readonly (string | false | undefined)[]
): string {
  return classes.filter(Boolean).join(" ");
}
