//
//  LicensesViewController.swift
//  ImageCompare
//
//  Created by Jimmy Shi on 23/08/2025.
//

import SwiftUI
import UIKit

final class LicensesViewController: UIViewController {
    private weak var textView: UITextView?
    private var licensesText: String = ""

    override func viewDidLoad() {
        super.viewDidLoad()
        title = "Licenses"
        view.backgroundColor = .systemBackground

        let tv = UITextView()
        tv.isEditable = false
        tv.alwaysBounceVertical = true
        tv.adjustsFontForContentSizeCategory = true
        tv.font = .preferredFont(forTextStyle: .body)
        tv.textContainerInset = UIEdgeInsets(top: 16, left: 16, bottom: 16, right: 16)
        tv.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(tv)
        NSLayoutConstraint.activate([
            tv.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor),
            tv.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor),
            tv.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            tv.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor)
        ])
        self.textView = tv

        navigationItem.largeTitleDisplayMode = .never
        navigationItem.rightBarButtonItem = UIBarButtonItem(
            barButtonSystemItem: .action,
            target: self,
            action: #selector(shareTapped)
        )

        loadLicenses()
    }

    private func loadLicenses() {
        if let url = Bundle.main.url(forResource: "Licenses", withExtension: "txt"),
           let s = try? String(contentsOf: url) {
            licensesText = s
            textView?.text = s
        } else {
            textView?.text = "Licenses.txt not found in app bundle."
        }
    }

    @objc private func shareTapped() {
        guard !licensesText.isEmpty else { return }
        let vc = UIActivityViewController(activityItems: [licensesText], applicationActivities: nil)
        present(vc, animated: true)
    }
}

/// SwiftUI wrapper for the UIKit Licenses screen.
struct LicensesScreen: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> LicensesViewController {
        LicensesViewController()
    }

    func updateUIViewController(_ uiViewController: LicensesViewController, context: Context) {
        // No-op; the screen is static.
    }
}
