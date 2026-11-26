import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ConfirmDialog, EmptyState, ErrorState, Table } from "../../src/components/ui";

describe("ui primitives", () => {
  it("renders empty and error states", async () => {
    const retry = vi.fn();
    render(<><EmptyState title="Nothing here" hint="Add data" /><ErrorState message="Boom" onRetry={retry} /></>);
    expect(screen.getByText("Nothing here")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Boom");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("confirm dialog only confirms on explicit action", async () => {
    const onConfirm = vi.fn();
    const onCancel = vi.fn();
    const { rerender } = render(<ConfirmDialog open={false} title="Delete?" body="x" onConfirm={onConfirm} onCancel={onCancel} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    rerender(<ConfirmDialog open title="Delete?" body="x" onConfirm={onConfirm} onCancel={onCancel} />);
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalled();
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("table shows an empty message instead of fake rows", () => {
    render(<Table rows={[]} columns={[{ key: "a", label: "A" }]} empty="No experiments" />);
    expect(screen.getByText("No experiments")).toBeInTheDocument();
  });
});
